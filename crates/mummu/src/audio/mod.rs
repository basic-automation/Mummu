//! Audio helpers shared by every audio model: the output stage
//! ([`post`]: noise gate, de-esser, compressor, loudness and limiter), and a
//! speech recogniser's input ([`mel`]).

pub mod post;
pub mod source;
pub mod mel;
