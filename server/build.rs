fn main() {
    let dir = std::env::var("ENGINE_DIR").unwrap_or_else(|_| format!("{}/../build", std::env::var("CARGO_MANIFEST_DIR").unwrap()));
    println!("cargo:rustc-link-search=native={dir}");
    println!("cargo:rustc-link-lib=dylib=engine");
    println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN:$ORIGIN/../../../build");
    println!("cargo:rerun-if-env-changed=ENGINE_DIR");
}
