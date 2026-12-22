//! ABI 1. See include/llmintent.h for buffer ownership and validity rules.
use super::*;
use std::{
    ffi::{c_char, CStr, CString},
    mem, ptr, slice,
};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Span {
    data: *const f64,
    len: usize,
}

fn valid<T>(p: *const T, n: usize) -> bool {
    !p.is_null()
        && (p as usize).is_multiple_of(mem::align_of::<T>())
        && n <= isize::MAX as usize / mem::size_of::<T>()
}

// Callers must supply readable storage for n elements, valid until return.
unsafe fn view<'a, T>(p: *const T, n: usize) -> Result<&'a [T], Error> {
    if n == 0 {
        return Ok(&[]);
    }
    if !valid(p, n) {
        return Err(Error::Pointer);
    }
    Ok(unsafe { slice::from_raw_parts(p, n) })
}

impl Span {
    unsafe fn get(&self) -> Result<&[f64], Error> {
        unsafe { view(self.data, self.len) }
    }
}
fn status(f: impl FnOnce() -> Result<(), Error>) -> i32 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => e as i32,
        Err(_) => 7,
    }
}

unsafe fn emit<T>(out: *mut T, v: T) -> Result<(), Error> {
    if !valid(out, 1) {
        return Err(Error::Pointer);
    }
    unsafe { out.write(v) };
    Ok(())
}
unsafe fn copy(out: *mut f64, n: usize, v: Vec<f64>) -> Result<(), Error> {
    if v.len() != n {
        return Err(Error::Shape);
    }
    if !valid(out, n) {
        return Err(Error::Pointer);
    }
    unsafe { ptr::copy_nonoverlapping(v.as_ptr(), out, n) };
    Ok(())
}

#[no_mangle]
pub extern "C" fn li_abi_version() -> u32 {
    1
}

#[no_mangle]
pub unsafe extern "C" fn li_sso_score(a: f64, b: f64, out: *mut f64) -> i32 {
    status(|| unsafe { emit(out, sso_score(a, b)?) })
}
#[no_mangle]
pub unsafe extern "C" fn li_entropy(p: Span, out: *mut f64) -> i32 {
    status(|| unsafe { emit(out, entropy(p.get()?)?) })
}
#[no_mangle]
pub unsafe extern "C" fn li_kl_divergence(p: Span, q: Span, out: *mut f64) -> i32 {
    status(|| unsafe { emit(out, kl_divergence(p.get()?, q.get()?)?) })
}
#[no_mangle]
pub unsafe extern "C" fn li_cosine_intensity(x: Span, y: Span, out: *mut f64) -> i32 {
    status(|| unsafe { emit(out, cosine_intensity(x.get()?, y.get()?)?) })
}
#[no_mangle]
pub unsafe extern "C" fn li_summarize_logits(x: Span, out: *mut LogitSummary) -> i32 {
    status(|| unsafe { emit(out, summarize_logits(x.get()?)?) })
}
#[no_mangle]
pub unsafe extern "C" fn li_readout(x: Span, w: Span, out: *mut f64, n: usize) -> i32 {
    status(|| unsafe { copy(out, n, readout(x.get()?, w.get()?)?) })
}
#[no_mangle]
pub unsafe extern "C" fn li_project_out(x: Span, d: Span, out: *mut f64, n: usize) -> i32 {
    status(|| unsafe { copy(out, n, project_out(x.get()?, d.get()?)?) })
}
#[no_mangle]
pub unsafe extern "C" fn li_steer(x: Span, d: Span, c: f64, out: *mut f64, n: usize) -> i32 {
    status(|| unsafe { copy(out, n, steer(x.get()?, d.get()?, c)?) })
}
#[no_mangle]
pub unsafe extern "C" fn li_patch(
    x: Span,
    donor: *const Span,
    indices: *const usize,
    count: usize,
    out: *mut f64,
    n: usize,
) -> i32 {
    status(|| unsafe {
        let d = if donor.is_null() {
            None
        } else {
            if !valid(donor, 1) {
                return Err(Error::Pointer);
            }
            Some((*donor).get()?)
        };
        copy(out, n, patch(x.get()?, d, view(indices, count)?)?)
    })
}

#[no_mangle]
pub unsafe extern "C" fn li_call_tool(
    _reserved: *const c_char,
    name: *const c_char,
    args: *const c_char,
    out: *mut *mut c_char,
) -> i32 {
    status(|| unsafe {
        emit(out, ptr::null_mut())?;
        let string = |p: *const c_char| {
            if p.is_null() {
                return Err(Error::Pointer);
            }
            CStr::from_ptr(p).to_str().map_err(|_| Error::Bridge)
        };
        let (text, result) = match call_tool(string(name)?, string(args)?) {
            Ok(s) => (s, Ok(())),
            Err(e) => (e.to_string(), Err(Error::Bridge)),
        };
        let s = CString::new(text).map_err(|_| Error::Bridge)?;
        out.write(s.into_raw());
        result
    })
}
#[no_mangle]
pub unsafe extern "C" fn li_native_tool(
    name: *const c_char,
    args: *const c_char,
    out: *mut *mut c_char,
) -> i32 {
    unsafe { li_call_tool(ptr::null(), name, args, out) }
}
type Handle = std::sync::Mutex<Model>;

// Map all UTF-8, JSON, checkpoint and execution errors to an owned diagnostic.
unsafe fn respond(
    out: *mut *mut c_char,
    f: impl FnOnce() -> anyhow::Result<Option<String>>,
) -> i32 {
    status(|| unsafe {
        emit(out, ptr::null_mut())?;
        let (s, result) = match f() {
            Ok(None) => return Ok(()),
            Ok(Some(s)) => (s, Ok(())),
            Err(e) => (format!("{e:#}"), Err(Error::Bridge)),
        };
        out.write(CString::new(s).map_err(|_| Error::Bridge)?.into_raw());
        result
    })
}
#[no_mangle]
pub unsafe extern "C" fn li_model_open(
    path: *const c_char,
    device: *const c_char,
    model: *mut *mut Handle,
    error: *mut *mut c_char,
) -> i32 {
    if path.is_null() || device.is_null() || !valid(model, 1) {
        return Error::Pointer as i32;
    }
    unsafe {
        model.write(ptr::null_mut());
        respond(error, || {
            let m = Model::load(
                CStr::from_ptr(path).to_str()?,
                CStr::from_ptr(device).to_str()?,
            )?;
            model.write(Box::into_raw(Box::new(Handle::new(m))));
            Ok(None)
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn li_model_run(
    model: *const Handle,
    request: *const c_char,
    out: *mut *mut c_char,
) -> i32 {
    if !valid(model, 1) || request.is_null() {
        return Error::Pointer as i32;
    }
    unsafe {
        respond(out, || {
            let value = serde_json::from_slice(CStr::from_ptr(request).to_bytes())?;
            let guard = (*model)
                .lock()
                .map_err(|_| anyhow::anyhow!("model unavailable after panic"))?;
            Ok(Some(guard.execute(value)?.to_string()))
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn li_model_tool(
    model: *const Handle,
    name: *const c_char,
    request: *const c_char,
    out: *mut *mut c_char,
) -> i32 {
    if !valid(model, 1) || request.is_null() || name.is_null() {
        return Error::Pointer as i32;
    }
    unsafe {
        respond(out, || {
            let args = serde_json::from_slice(CStr::from_ptr(request).to_bytes())?;
            let guard = (*model)
                .lock()
                .map_err(|_| anyhow::anyhow!("model unavailable after panic"))?;
            Ok(Some(
                guard
                    .call_tool(CStr::from_ptr(name).to_str()?, &args)?
                    .to_string(),
            ))
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn li_model_free(model: *mut Handle) {
    if !model.is_null() {
        status(|| {
            drop(unsafe { Box::from_raw(model) });
            Ok(())
        });
    }
}
#[no_mangle]
pub unsafe extern "C" fn li_string_free(p: *mut c_char) {
    if !p.is_null() {
        drop(unsafe { CString::from_raw(p) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejected_calls_do_not_mutate_output() {
        let data = [0., 1.];
        let x = Span {
            data: data.as_ptr(),
            len: 2,
        };
        let mut out = -1.0;
        unsafe {
            assert_eq!(li_entropy(x, ptr::null_mut()), 5);
            assert_eq!(
                li_entropy(
                    Span {
                        data: ptr::null(),
                        len: 2
                    },
                    &mut out
                ),
                5
            );
            assert_eq!(li_project_out(x, x, &mut out, 1), 1);
            assert_eq!(li_patch(x, ptr::null(), ptr::null(), 1, &mut out, 1), 5);
        }
        assert_eq!(out, -1.0);
    }
}
