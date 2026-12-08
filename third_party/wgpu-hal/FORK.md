# Patched `wgpu-hal`

Vendored copy of `wgpu-hal` from `gfx-rs/wgpu` at revision `cddb2f5d80dc0009b2ef6767635140cacf90a007` (matching `wgpu` in the root `Cargo.toml`).

Patches over upstream:
- `dx12::Instance::expose_adapter(luid)`: exposes a single Direct3D 12 adapter without creating an `ID3D12Device` on every other adapter during enumeration.
- `dx12::Adapter::expose` and `dx12::Instance::expose_adapter`: logs (`log::warn!`, failure path only) the exact `D3D12CreateDevice` `HRESULT` and rejection reasons without panicking on `GetDesc2` or `CheckFeatureSupport`.
- `gles::wgl`: 2 MiB stack for the WGL context thread (for OpenGL ICDs whose pixel format setup exceeds 256 KiB), no `.unwrap()` in WGL `Drop` implementations, and leaking `glow::Context` if `make_current` fails during `Drop`.
- `vulkan::swapchain::native` (`create_swapchain`): logs (`log::warn!`, failure path only) the `vk::Result` and requested parameters when `vkCreateSwapchainKHR` fails.
