//! CPU capabilities shared by checksum dispatchers. A hosted build probes the
//! CPU and OS; a core-only build relies exclusively on its compilation target.

#[cfg(target_arch = "x86_64")]
macro_rules! x86_features {
    ($($name:ident => [$($feature:tt),+]),+ $(,)?) => {
        $(
            #[inline]
            pub fn $name() -> bool {
                #[cfg(feature = "std")]
                { $(std::is_x86_feature_detected!($feature))&&+ }
                #[cfg(not(feature = "std"))]
                { cfg!(all($(target_feature = $feature),+)) }
            }
        )+
    };
}

#[cfg(target_arch = "x86_64")]
x86_features! {
    is_enabled_pclmulqdq => ["pclmulqdq", "sse4.1"],
    is_enabled_avx => ["avx"],
    is_enabled_avx2 => ["avx2"],
    is_enabled_avx512_bytes => ["avx512f", "avx512bw"],
    is_enabled_vpclmul256 => ["vpclmulqdq", "avx2"],
    is_enabled_vpclmul512 => ["vpclmulqdq", "avx512f"],
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub fn is_enabled_crc() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_aarch64_feature_detected!("crc")
    }

    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "crc")
    }
}
