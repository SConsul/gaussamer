fn main() {
    println!("cargo:rerun-if-changed=src/cuda/kernels");
    #[cfg(feature = "cuda-cpu")]
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .opt_level(2)
        .file("src/cuda/kernels/cpu.cpp")
        .compile("gaussamer_cuda_kernels");
}
