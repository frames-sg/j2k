//! Messages for the `log` crate, which a build has only with the feature
//! `logging`.

macro_rules! log_message {
    ($level:ident: $($message:tt)+) => {{
        #[cfg(feature = "logging")]
        ::log::$level!($($message)+);
        // Without it the message must still be valid and use its arguments.
        #[cfg(not(feature = "logging"))]
        let _ = ::core::format_args!($($message)+);
    }};
}
