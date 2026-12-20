// Keep consumers relocatable when the SDK moves out of Cargo's target tree.
fn main() {
    match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux" | "freebsd") => {
            println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libllmintent_native.so");
        }
        Ok("macos") => {
            println!(
                "cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libllmintent_native.dylib"
            );
        }
        _ => {}
    }
}
