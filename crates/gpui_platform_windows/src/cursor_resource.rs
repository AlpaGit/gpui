//! BUBBLE: formes utilisées par Chromium lorsque Windows n'a pas de curseur système.

use std::sync::OnceLock;

use gpui::CursorStyle;
use gpui_util::ResultExt;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateIconFromResourceEx, HCURSOR, LR_DEFAULTCOLOR, LR_DEFAULTSIZE, LR_SHARED,
};

use crate::SafeCursor;

/// Win32 lit un RT_CURSOR aligné sur un DWORD.
#[repr(align(4))]
struct Resource<const N: usize>([u8; N]);

/// Construit le RT_CURSOR à la compilation : position du point actif suivie du DIB.
const fn resource<const N: usize>(file: &[u8], entry: usize) -> Resource<N> {
    let hot = 6 + 16 * entry + 4;
    let size = u32::from_le_bytes([file[hot + 4], file[hot + 5], file[hot + 6], file[hot + 7]]);
    let offset =
        u32::from_le_bytes([file[hot + 8], file[hot + 9], file[hot + 10], file[hot + 11]]) as usize;
    assert!(size as usize == N - 4 && offset + N - 4 <= file.len());
    let mut bytes = [0; N];
    let mut i = 0;
    while i < 4 {
        bytes[i] = file[hot + i];
        i += 1;
    }
    while i < N {
        bytes[i] = file[offset + i - 4];
        i += 1;
    }
    Resource(bytes)
}

macro_rules! chromium {
    ($file:literal, $entry:expr, $size:expr) => {{
        static IMAGE: Resource<$size> = resource(
            include_bytes!(concat!("../cursors/", $file, ".cur")),
            $entry,
        );
        static CURSOR: OnceLock<Option<SafeCursor>> = OnceLock::new();
        CURSOR
            .get_or_init(|| {
                // SAFETY: IMAGE est un RT_CURSOR immuable, complet, aligné et statique.
                // LR_DEFAULTSIZE demande la taille système et LR_SHARED en laisse la
                // destruction au système.
                unsafe {
                    CreateIconFromResourceEx(
                        &IMAGE.0,
                        false,
                        0x0003_0000,
                        0,
                        0,
                        LR_DEFAULTCOLOR | LR_DEFAULTSIZE | LR_SHARED,
                    )
                }
                .log_err()
                .map(|icon| HCURSOR(icon.0).into())
            })
            .as_ref()
            .map(|cursor| **cursor)
    }};
}

pub(crate) fn load(style: CursorStyle) -> Option<HCURSOR> {
    match style {
        CursorStyle::OpenHand => chromium!("hand_grab", 1, 3244),
        CursorStyle::ClosedHand => chromium!("hand_grabbing", 1, 3244),
        CursorStyle::DragCopy => chromium!("copy", 0, 308),
        CursorStyle::Cell => chromium!("cell", 0, 308),
        CursorStyle::ZoomIn => chromium!("zoom_in", 0, 308),
        CursorStyle::ResizeRow => chromium!("row_resize", 0, 308),
        _ => None,
    }
}
