//! CPU and GPU execution share one row-major [out, in] weight layout.
use anyhow::{anyhow, bail, ensure, Context as _, Result};
use opencl3::{
    command_queue::CommandQueue,
    context::Context,
    device::{get_all_devices, Device, CL_DEVICE_TYPE_GPU},
    kernel::{ExecuteKernel, Kernel},
    memory::{Buffer, CL_MEM_READ_ONLY, CL_MEM_WRITE_ONLY},
    program::Program,
    types::CL_BLOCKING,
};
use serde_json::{json, Value};
use std::{cell::Cell, ptr};

const SOURCE: &str = r#"
kernel void project(global const float *w, global const float *x,
                    global float *y, uint cols) {
    local float acc[64];
    size_t lane = get_local_id(0), row = get_group_id(0);
    float s = 0.0f;
    for (size_t j=lane; j<cols; j+=64)
        s = fma(w[row*(size_t)cols+j], x[j], s);
    acc[lane] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint n=32; n>0; n>>=1) {
        if (lane<n) acc[lane] += acc[lane+n];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!lane) y[row] = acc[0];
}
"#;

pub fn devices() -> Vec<Value> {
    get_all_devices(CL_DEVICE_TYPE_GPU)
        .unwrap_or_default()
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            let d = Device::new(id);
            json!({"device":format!("gpu:{i}"),"name":d.name().unwrap_or_default(),
            "vendor":d.vendor().unwrap_or_default(),"memory_bytes":d.global_mem_size().unwrap_or(0),
            "driver":d.driver_version().unwrap_or_default()})
        })
        .collect()
}

pub(crate) struct Gpu {
    pub(crate) kernels: std::collections::HashMap<String, Kernel>,
    context: Context,
    pub(crate) queue: CommandQueue,
    kernel: Kernel,
    name: String,
    max_alloc: u64,
}
impl Gpu {
    fn new(index: usize) -> Result<Self> {
        let devices = get_all_devices(CL_DEVICE_TYPE_GPU).map_err(|e| anyhow!("OpenCL: {e}"))?;
        let device = Device::new(
            *devices
                .get(index)
                .context("requested OpenCL GPU not found")?,
        );
        let context = Context::from_device(&device)?;
        #[allow(deprecated)]
        let queue = CommandQueue::create_default(&context, 0)?;
        let program = Program::create_and_build_from_source(
            &context,
            &format!("{SOURCE}\n{}", include_str!("decoder.cl")),
            "",
        )
        .map_err(|e| anyhow!("OpenCL program: {e}"))?;
        let kernel = Kernel::create(&program, "project")?;
        let mut kernels = std::collections::HashMap::new();
        for name in [
            "embedding",
            "dense",
            "normalize",
            "unpack",
            "rotary",
            "remember",
            "attention",
            "mix_values",
            "residual",
            "activate",
            "intervene",
            "predict",
            "report",
        ] {
            kernels.insert(name.to_owned(), Kernel::create(&program, name)?);
        }
        Ok(Self {
            kernels,
            context,
            queue,
            kernel,
            name: device.name()?,
            max_alloc: device.max_mem_alloc_size()?,
        })
    }

    pub(crate) fn alloc(&self, n: usize) -> Result<Buffer<f32>> {
        ensure!(
            n > 0 && n <= u32::MAX as usize && (n as u64) * 4 <= self.max_alloc,
            "GPU scratch allocation exceeds device limit"
        );
        // All device buffers contain exactly n f32 values.
        Ok(unsafe {
            Buffer::create(
                &self.context,
                opencl3::memory::CL_MEM_READ_WRITE,
                n,
                ptr::null_mut(),
            )?
        })
    }
    pub(crate) fn upload(&self, v: &[f32]) -> Result<Buffer<f32>> {
        ensure!(
            !v.is_empty() && std::mem::size_of_val(v) as u64 <= self.max_alloc,
            "buffer exceeds GPU allocation limit"
        );
        // Copy synchronously so the input never outlives its Rust owner.
        unsafe {
            let mut b = Buffer::create(&self.context, CL_MEM_READ_ONLY, v.len(), ptr::null_mut())?;
            self.queue
                .enqueue_write_buffer(&mut b, CL_BLOCKING, 0, v, &[])?;
            Ok(b)
        }
    }

    fn apply(&self, w: &Buffer<f32>, x: &[f32], y: &mut [f32]) -> Result<()> {
        let input = self.upload(x)?;
        let cols = u32::try_from(x.len())?;
        let work = y.len().checked_mul(64).context("launch size overflow")?;
        // Shape validation in Linear guarantees exactly rows * cols weights.
        unsafe {
            let output =
                Buffer::<f32>::create(&self.context, CL_MEM_WRITE_ONLY, y.len(), ptr::null_mut())?;
            ExecuteKernel::new(&self.kernel)
                .set_arg(w)
                .set_arg(&input)
                .set_arg(&output)
                .set_arg(&cols)
                .set_global_work_size(work)
                .set_local_work_size(64)
                .enqueue_nd_range(&self.queue)?;
            self.queue
                .enqueue_read_buffer(&output, CL_BLOCKING, 0, y, &[])?;
        }
        Ok(())
    }
}

pub struct Compute {
    pub(crate) gpu: Option<Gpu>,
    pub(crate) launches: Cell<u64>,
    fallback: Option<String>,
}
impl Compute {
    pub fn new(device: &str) -> Result<Self> {
        let mut fallback = None;
        let gpu = match device {
            "cpu" => None,
            "auto" => match Gpu::new(0) {
                Ok(g) => Some(g),
                Err(e) => {
                    fallback = Some(e.to_string());
                    None
                }
            },
            "gpu" => Some(Gpu::new(0)?),
            s if s.starts_with("gpu:") => Some(Gpu::new(s[4..].parse()?)?),
            _ => bail!("choose cpu, auto, gpu or gpu:N"),
        };
        Ok(Self {
            gpu,
            launches: Cell::new(0),
            fallback,
        })
    }
    pub fn info(&self) -> Value {
        json!({"backend":if self.gpu.is_some(){"opencl"}else{"cpu"},
            "gpu":self.gpu.as_ref().map(|g| &g.name),"gpu_dispatches":self.launches.get(),
            "fallback":self.fallback,"precision":"f32"})
    }
    pub fn readout(&self, state: &[f32], weights: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            !state.is_empty() && !weights.is_empty() && weights.len().is_multiple_of(state.len()),
            "expected [vocab,hidden] weights"
        );
        let layer = Linear::new(self, weights.to_vec(), state.len(), Vec::new())?;
        layer.apply(self, state)
    }
}
enum Storage {
    Host(Vec<f32>),
    Gpu(Buffer<f32>),
}
pub(crate) struct Linear {
    storage: Storage,
    bias: Vec<f32>,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
}
impl Linear {
    pub(crate) fn row(&self, dev: &Compute, index: usize) -> Result<Vec<f32>> {
        ensure!(index < self.rows, "row outside weight matrix");
        let start = index * self.cols;
        match &self.storage {
            Storage::Host(w) => Ok(w[start..start + self.cols].to_vec()),
            Storage::Gpu(w) => {
                let mut row = vec![0.; self.cols];
                let g = dev.gpu.as_ref().context("missing GPU")?;
                // Validated row, blocking copy, packed bias excluded.
                unsafe {
                    g.queue
                        .enqueue_read_buffer(w, CL_BLOCKING, start * 4, &mut row, &[])?;
                }
                Ok(row)
            }
        }
    }
    pub(crate) fn buffer(&self) -> Result<&Buffer<f32>> {
        match &self.storage {
            Storage::Gpu(b) => Ok(b),
            _ => bail!("expected GPU weights"),
        }
    }
    pub(crate) fn has_bias(&self) -> bool {
        !self.bias.is_empty()
    }
    pub fn new(device: &Compute, w: Vec<f32>, cols: usize, bias: Vec<f32>) -> Result<Self> {
        ensure!(
            cols > 0 && !w.is_empty() && w.len().is_multiple_of(cols),
            "bad projection shape"
        );
        let rows = w.len() / cols;
        ensure!(bias.is_empty() || bias.len() == rows, "bad bias width");
        let storage = match &device.gpu {
            Some(g) => {
                let mut packed = w;
                packed.extend(&bias);
                Storage::Gpu(g.upload(&packed)?)
            }
            None => Storage::Host(w),
        };
        Ok(Self {
            storage,
            bias,
            cols,
            rows,
        })
    }
    pub fn apply(&self, device: &Compute, x: &[f32]) -> Result<Vec<f32>> {
        ensure!(x.len() == self.cols, "projection width mismatch");
        let mut y = vec![0.; self.rows];
        match &self.storage {
            Storage::Host(w) => {
                // Disjoint contiguous buffers with exactly [rows,cols] x [cols,1].
                unsafe {
                    matrixmultiply::sgemm(
                        self.rows,
                        self.cols,
                        1,
                        1.,
                        w.as_ptr(),
                        self.cols as isize,
                        1,
                        x.as_ptr(),
                        1,
                        1,
                        0.,
                        y.as_mut_ptr(),
                        1,
                        1,
                    )
                };
            }
            Storage::Gpu(w) => {
                device
                    .gpu
                    .as_ref()
                    .context("GPU context missing")?
                    .apply(w, x, &mut y)?;
                device.launches.set(device.launches.get() + 1);
            }
        }
        for (a, b) in y.iter_mut().zip(&self.bias) {
            *a += b;
        }
        ensure!(y.iter().all(|v| v.is_finite()), "nonfinite projection");
        Ok(y)
    }
}
