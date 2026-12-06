//! Pure-safe Vulkan `wgpu` context supporting both windowed `winit` surfaces and headless
//! `lavapipe` initialization.

use std::future::Future;
use std::pin::pin;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};

use anyhow::{Context as _, Result};

static GPU_INIT: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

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
    /// Create a headless Vulkan context on lavapipe or return an error if it is unavailable.
    pub fn new_headless() -> Result<Self> {
        let _init = GPU_INIT.lock().unwrap_or_else(PoisonError::into_inner);
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(desc);
        let adapter = block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
            .into_iter()
            .find(|adapter| {
                let info = adapter.get_info();
                info.device_type == wgpu::DeviceType::Cpu && info.name.starts_with("llvmpipe")
            })
            .context("Mesa lavapipe Vulkan adapter (llvmpipe) is unavailable")?;
        let gpu = Self::from_adapter(instance, adapter)?;
        log::info!(
            "Headless Vulkan adapter: {} ({})",
            gpu.adapter_info.name,
            gpu.adapter_info.driver_info
        );
        Ok(gpu)
    }

    /// Create a Vulkan context compatible with an existing `winit` window surface.
    pub fn new_for_surface(
        instance: wgpu::Instance,
        surface: &wgpu::Surface<'_>,
        force_fallback: bool,
    ) -> Result<Self> {
        let _init = GPU_INIT.lock().unwrap_or_else(PoisonError::into_inner);
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: if force_fallback {
                wgpu::PowerPreference::LowPower
            } else {
                wgpu::PowerPreference::HighPerformance
            },
            force_fallback_adapter: force_fallback,
            compatible_surface: Some(surface),
            apply_limit_buckets: false,
        }))
        .with_context(|| {
            if force_fallback {
                "request software Vulkan adapter (lavapipe)"
            } else {
                "request Vulkan GPU adapter"
            }
        })?;
        Self::from_adapter(instance, adapter)
    }

    fn from_adapter(instance: wgpu::Instance, adapter: wgpu::Adapter) -> Result<Self> {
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
