// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lets the tests run the decoder and the flowcharts on the same data.

use super::reference;
use crate::j2c::mq::{MqContext, MqDecoder};

/// One MQ decoder design.
pub(crate) trait Design<'a> {
    type Context: Copy;
    const NAME: &'static str;
    fn context(index: u8, mps: u8) -> Self::Context;
    fn state(cx: Self::Context) -> (u8, u8);
    fn start(data: &'a [u8]) -> Self;
    fn decode(&mut self, cx: &mut Self::Context) -> u32;
}

impl<'a> Design<'a> for reference::Decoder<'a> {
    type Context = reference::Cx;
    const NAME: &'static str = "reference (flowcharts)";
    fn context(i: u8, mps: u8) -> reference::Cx {
        reference::Cx { i, mps }
    }
    fn state(cx: reference::Cx) -> (u8, u8) {
        (cx.i, cx.mps)
    }
    fn start(data: &'a [u8]) -> Self {
        Self::new(data)
    }
    #[inline]
    fn decode(&mut self, cx: &mut reference::Cx) -> u32 {
        Self::decode(self, cx)
    }
}

impl<'a> Design<'a> for reference::SoftwareDecoder<'a> {
    type Context = reference::Cx;
    const NAME: &'static str = "reference (Annex J.1)";
    fn context(i: u8, mps: u8) -> reference::Cx {
        reference::Cx { i, mps }
    }
    fn state(cx: reference::Cx) -> (u8, u8) {
        (cx.i, cx.mps)
    }
    fn start(data: &'a [u8]) -> Self {
        Self::new(data)
    }
    #[inline]
    fn decode(&mut self, cx: &mut reference::Cx) -> u32 {
        Self::decode(self, cx)
    }
}

impl<'a> Design<'a> for MqDecoder<'a> {
    type Context = MqContext;
    const NAME: &'static str = "crate";
    fn context(index: u8, mps: u8) -> MqContext {
        MqContext::new(index, mps).unwrap()
    }
    fn state(cx: MqContext) -> (u8, u8) {
        (cx.index(), cx.mps())
    }
    fn start(data: &'a [u8]) -> Self {
        Self::new(data)
    }
    #[inline]
    fn decode(&mut self, cx: &mut MqContext) -> u32 {
        Self::decode(self, cx)
    }
}
