//! Pure-safe Vulkan `wgpu` context supporting both windowed `winit` surfaces and headless
//! `lavapipe` initialization.

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};

use anyhow::{Context as _, Result};

/// Zero-dependency pure-safe `block_on` for synchronous `wgpu` initialization.
pub fn block_on<F: Future>(future: F) -> F::Output {
    struct ThreadWaker(Thread);
    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }

    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(future);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => thread::park(),
        }
    }
}

/// Shared Vulkan `wgpu` runtime objects.
pub struct GpuContext {
    /// Vulkan instance.
    pub instance: wgpu::Instance,
    /// Selected Vulkan adapter.
    pub adapter: wgpu::Adapter,
    /// Logical GPU device.
    pub device: wgpu::Device,
    /// Command queue.
    pub queue: wgpu::Queue,
    /// Adapter description (hardware GPU or lavapipe).
    pub adapter_info: wgpu::AdapterInfo,
}

impl GpuContext {
    /// Create a headless Vulkan context (`force_fallback = true` selects software `lavapipe`).
    pub fn new_headless(force_fallback: bool) -> Result<Self> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(desc);
        Self::from_instance(instance, None, force_fallback)
    }

    /// Create a Vulkan context compatible with an existing `winit` window surface.
    pub fn new_for_surface(
        instance: wgpu::Instance,
        surface: &wgpu::Surface<'_>,
        force_fallback: bool,
    ) -> Result<Self> {
        Self::from_instance(instance, Some(surface), force_fallback)
    }

    fn from_instance(
        instance: wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
        force_fallback: bool,
    ) -> Result<Self> {
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: if force_fallback {
                wgpu::PowerPreference::LowPower
            } else {
                wgpu::PowerPreference::HighPerformance
            },
            force_fallback_adapter: force_fallback,
            compatible_surface,
            apply_limit_buckets: false,
        }))
        .with_context(|| {
            if force_fallback {
                "request software Vulkan adapter (lavapipe)"
            } else {
                "request Vulkan GPU adapter"
            }
        })?;

        let adapter_info = adapter.get_info();
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("clamp-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
        }))
        .context("request wgpu device")?;

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            adapter_info,
        })
    }

    /// Block until all submitted GPU commands complete.
    pub fn wait_idle(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("poll wgpu device")?;
        Ok(())
    }
}
