//! BUBBLE: cursors using an application image and an explicit hot spot.

use base64::{Engine as _, engine::general_purpose::STANDARD};

use crate::CursorStyle;

/// An application cursor stored as a PNG. Size and hot spot are in logical pixels.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct CursorImage {
    png: &'static [u8],
    size: [u16; 2],
    hotspot: [u16; 2],
}

/// Identity of immutable image bytes and the selected hot spot, for platform caches.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct CursorImageKey {
    address: usize,
    length: usize,
    hotspot: [u16; 2],
}

impl CursorImage {
    /// The supplied dimensions must match the PNG.
    pub const fn new(png: &'static [u8], size: [u16; 2], hotspot: [u16; 2]) -> Self {
        assert!(hotspot[0] < size[0] && hotspot[1] < size[1]);
        Self { png, size, hotspot }
    }

    /// Encoded PNG bytes.
    pub fn png(&self) -> &'static [u8] {
        self.png
    }

    /// Width and height in logical pixels.
    pub fn size(&self) -> [u16; 2] {
        self.size
    }

    /// Offset of the active point from the top left, in logical pixels.
    pub fn hotspot(&self) -> [u16; 2] {
        self.hotspot
    }

    /// Stable identity for caching a platform representation.
    pub fn key(&self) -> CursorImageKey {
        CursorImageKey {
            address: self.png.as_ptr() as usize,
            length: self.png.len(),
            hotspot: self.hotspot,
        }
    }

    /// The browser representation of the image and its hot spot.
    pub fn css(&self) -> String {
        let [x, y] = self.hotspot;
        format!(
            "url(data:image/png;base64,{}) {x} {y}, auto",
            STANDARD.encode(self.png)
        )
    }
}

/// A cursor recorded by window painting.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum HoverCursor {
    /// A built-in cursor style.
    Style(CursorStyle),
    /// An application image with its hot spot.
    Image(&'static CursorImage),
}
