# gpui

Standalone public fork of Zed's [GPUI](https://github.com/zed-industries/zed) UI framework (base revision `b5cd310b3b54dfc659fcc06453e6358843dfe216`, Apache-2.0), hardened for multi-window real-time applications and games on `wgpu`.

## What this fork adds over upstream Zed

- **Windows on `gpui_wgpu`**: unified `wgpu` backend on Windows (Direct3D 12, Vulkan, GL/ANGLE, WARP fallback) with single-adapter DXGI probing (`dx12_selection`), discrete-GPU-first multi-API pass selection, swapchain validation during adapter selection, and optional `BUBBLE_GPU_BACKEND` / `set_native_backend` override.
- **External GPU textures and surfaces**: `SurfaceSource::ExternalTexture` and `Window::paint_external_texture` backed by `gpui_wgpu::ExternalTexture` / `external_gpu()` so host renderers share the same `wgpu::Device` and `wgpu::Queue` with zero CPU readback.
- **Device loss recovery**: shared device recovery authority (`gpui_wgpu::recovery`) that recreates the GPU device/queue off the UI thread and notifies external renderers via `watch_external_gpu`.
- **UI rendering features**: image effects (tint, brightness, saturate, hue-rotate, grayscale, mirror, rotation, scale), group opacity layers (`Window::with_opacity_layer`), inherited rounded content masks (`Window::with_rounded_content_mask`), external texture bind-group caching, and on-demand path texture cleanup.
- **Single-threaded WASM support**: `MaybeSend` executor bounds and `gpui_wgpu` WebGL/WebGPU support without requiring WASM atomics.
- **External `wgpu` fork**: depends directly on [`AlpaGit/wgpu`](https://github.com/AlpaGit/wgpu) (`wgpu`, `wgpu-hal`, `naga`) for single-adapter DX12 `expose_adapter(luid)`, DX12/Vulkan HRESULT/`vk::Result` logging, WGL 2 MiB thread stack + safe `Drop`, and `Device::poll` `PollError::DeviceLost` on DX12 removal.
- **Bundled `third_party/taffy`**: bounded min/max contribution fix for flex containers.

## Using from another Cargo workspace

Because Cargo ignores `[patch]` tables from Git dependencies, consumers should mirror the `[patch.crates-io]` entries from this repository's root `Cargo.toml` (pointing `taffy` to this repository at the same `rev`, plus Zed's five upstream `crates-io` patches), and point `wgpu` / `naga` to the same `AlpaGit/wgpu` revision.

## License

Apache-2.0 (see `LICENSE-APACHE` and individual crate licenses under `crates/` and `third_party/`).
