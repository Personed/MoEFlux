//! Correctness-first Vulkan compute execution for quantized matvec kernels.
//!
//! This initial backend uses host-visible memory for everything so it runs on any
//! Vulkan 1.1+ device including lavapipe. Device-local residency, staging and
//! persistent weight buffers for Polaris are built on top of these primitives.

use ash::vk;
use moeflux_core::{MoefluxError, Result};

pub struct VulkanContext {
    _entry: ash::Entry,
    pub instance: ash::Instance,
    pub device: ash::Device,
    pub physical_device: vk::PhysicalDevice,
    pub queue: vk::Queue,
    pub queue_family_index: u32,
    pub device_name: String,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

impl VulkanContext {
    /// Create a context on the best available compute device, preferring discrete GPUs.
    pub fn create() -> Result<Self> {
        let entry = unsafe { ash::Entry::load() }.map_err(|error| {
            MoefluxError::Backend(format!("vulkan loader unavailable: {error}"))
        })?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"moeflux")
            .application_version(0)
            .engine_name(c"moeflux")
            .engine_version(0)
            .api_version(vk::API_VERSION_1_1);
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&create_info, None) }.map_err(|error| {
            MoefluxError::Backend(format!("vulkan instance creation failed: {error:?}"))
        })?;
        let physical_devices =
            unsafe { instance.enumerate_physical_devices() }.map_err(|error| {
                MoefluxError::Backend(format!("device enumeration failed: {error:?}"))
            })?;
        if physical_devices.is_empty() {
            unsafe { instance.destroy_instance(None) };
            return Err(MoefluxError::Backend("no vulkan physical devices".into()));
        }
        let mut chosen = None;
        for physical in &physical_devices {
            let queue_families =
                unsafe { instance.get_physical_device_queue_family_properties(*physical) };
            let compute_family = queue_families
                .iter()
                .enumerate()
                .find_map(|(index, family)| {
                    family
                        .queue_flags
                        .contains(vk::QueueFlags::COMPUTE)
                        .then_some(index as u32)
                });
            let Some(family) = compute_family else {
                continue;
            };
            let properties = unsafe { instance.get_physical_device_properties(*physical) };
            let rank = match properties.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                vk::PhysicalDeviceType::CPU => 1,
                _ => 0,
            };
            if chosen
                .as_ref()
                .map(|(best_rank, _, _)| rank > *best_rank)
                .unwrap_or(true)
            {
                chosen = Some((rank, *physical, family));
            }
        }
        let Some((_, physical_device, queue_family_index)) = chosen else {
            unsafe { instance.destroy_instance(None) };
            return Err(MoefluxError::Backend(
                "no vulkan device with a compute queue".into(),
            ));
        };
        let properties = unsafe { instance.get_physical_device_properties(physical_device) };
        let device_name = unsafe {
            std::ffi::CStr::from_ptr(properties.device_name.as_ptr())
                .to_string_lossy()
                .into_owned()
        };
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let queue_priorities = [1.0_f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&queue_priorities)];
        let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info);
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .map_err(|error| MoefluxError::Backend(format!("device creation failed: {error:?}")))?;
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
        Ok(Self {
            _entry: entry,
            instance,
            device,
            physical_device,
            queue,
            queue_family_index,
            device_name,
            memory_properties,
        })
    }

    fn find_memory_type(&self, type_bits: u32, flags: vk::MemoryPropertyFlags) -> Result<u32> {
        (0..self.memory_properties.memory_type_count)
            .find(|index| {
                (type_bits & (1 << index)) != 0
                    && self.memory_properties.memory_types[*index as usize]
                        .property_flags
                        .contains(flags)
            })
            .ok_or_else(|| MoefluxError::Backend("no compatible vulkan memory type".into()))
    }

    /// Allocate a host-visible storage buffer and upload initial contents.
    pub fn upload_buffer(
        &self,
        bytes: &[u8],
        usage_extra: vk::BufferUsageFlags,
    ) -> Result<GpuBuffer> {
        let size = bytes.len().max(4) as vk::DeviceSize;
        let buffer_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER | usage_extra)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.device.create_buffer(&buffer_info, None) }
            .map_err(|error| MoefluxError::Backend(format!("buffer creation failed: {error:?}")))?;
        let requirements = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let memory_type = self.find_memory_type(
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type);
        let memory =
            unsafe { self.device.allocate_memory(&alloc_info, None) }.map_err(|error| {
                MoefluxError::Backend(format!("memory allocation failed: {error:?}"))
            })?;
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|error| MoefluxError::Backend(format!("memory bind failed: {error:?}")))?;
        unsafe {
            let mapping = self
                .device
                .map_memory(memory, 0, requirements.size, vk::MemoryMapFlags::empty())
                .map_err(|error| MoefluxError::Backend(format!("memory map failed: {error:?}")))?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapping as *mut u8, bytes.len());
            self.device.unmap_memory(memory);
        }
        Ok(GpuBuffer {
            buffer,
            memory,
            size: requirements.size,
        })
    }

    /// Upload to device-local memory when available, staging through a host-visible
    /// buffer. Falls back to host-visible memory on software/integrated devices.
    /// Persistent weights use this path so VRAM residency is real on Polaris.
    pub fn upload_buffer_device_local(&self, bytes: &[u8]) -> Result<GpuBuffer> {
        let size = bytes.len().max(4) as vk::DeviceSize;
        let buffer_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.device.create_buffer(&buffer_info, None) }
            .map_err(|error| MoefluxError::Backend(format!("buffer creation failed: {error:?}")))?;
        let requirements = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let device_local_type = self.find_memory_type(
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        );
        let Ok(memory_type) = device_local_type else {
            unsafe { self.device.destroy_buffer(buffer, None) };
            return self.upload_buffer(bytes, vk::BufferUsageFlags::empty());
        };
        // If the device-local type is also host-visible (integrated/software), upload directly.
        let flags = self.memory_properties.memory_types[memory_type as usize].property_flags;
        if flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            unsafe { self.device.destroy_buffer(buffer, None) };
            return self.upload_buffer(bytes, vk::BufferUsageFlags::empty());
        }
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type);
        let memory =
            unsafe { self.device.allocate_memory(&alloc_info, None) }.map_err(|error| {
                unsafe { self.device.destroy_buffer(buffer, None) };
                MoefluxError::Backend(format!("device-local allocation failed: {error:?}"))
            })?;
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }.map_err(|error| {
            unsafe {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
            }
            MoefluxError::Backend(format!("memory bind failed: {error:?}"))
        })?;
        let staging = self.upload_buffer(bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let copy_result = self.run_compute(|command_buffer| unsafe {
            let region = vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(0)
                .size(size);
            self.device
                .cmd_copy_buffer(command_buffer, staging.buffer, buffer, &[region]);
        });
        self.free_buffer(staging);
        copy_result?;
        Ok(GpuBuffer {
            buffer,
            memory,
            size: requirements.size,
        })
    }

    pub fn create_buffer(&self, size: u64) -> Result<GpuBuffer> {
        let zeros = vec![0_u8; size.max(4) as usize];
        self.upload_buffer(&zeros, vk::BufferUsageFlags::empty())
    }

    pub fn read_buffer(&self, gpu: &GpuBuffer, len: usize) -> Result<Vec<u8>> {
        unsafe {
            let mapping = self
                .device
                .map_memory(
                    gpu.memory,
                    0,
                    len as vk::DeviceSize,
                    vk::MemoryMapFlags::empty(),
                )
                .map_err(|error| MoefluxError::Backend(format!("memory map failed: {error:?}")))?;
            let mut out = vec![0_u8; len];
            std::ptr::copy_nonoverlapping(mapping as *const u8, out.as_mut_ptr(), len);
            self.device.unmap_memory(gpu.memory);
            Ok(out)
        }
    }

    pub fn free_buffer(&self, gpu: GpuBuffer) {
        unsafe {
            self.device.destroy_buffer(gpu.buffer, None);
            self.device.free_memory(gpu.memory, None);
        }
    }

    /// Submit one-time compute work for `record` and wait for completion.
    pub fn run_compute(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(self.queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { self.device.create_command_pool(&pool_info, None) }
            .map_err(|error| MoefluxError::Backend(format!("command pool failed: {error:?}")))?;
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let command_buffer = unsafe { self.device.allocate_command_buffers(&alloc_info) }
            .map_err(|error| MoefluxError::Backend(format!("command alloc failed: {error:?}")))?[0];
        unsafe {
            self.device
                .begin_command_buffer(command_buffer, &vk::CommandBufferBeginInfo::default())
                .map_err(|error| {
                    MoefluxError::Backend(format!("command begin failed: {error:?}"))
                })?;
            record(command_buffer);
            self.device
                .end_command_buffer(command_buffer)
                .map_err(|error| MoefluxError::Backend(format!("command end failed: {error:?}")))?;
            let buffers = [command_buffer];
            let submit = vk::SubmitInfo::default().command_buffers(&buffers);
            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|error| MoefluxError::Backend(format!("fence failed: {error:?}")))?;
            self.device
                .queue_submit(self.queue, &[submit], fence)
                .map_err(|error| {
                    MoefluxError::Backend(format!("queue submit failed: {error:?}"))
                })?;
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|error| MoefluxError::Backend(format!("fence wait failed: {error:?}")))?;
            self.device.destroy_fence(fence, None);
            self.device.destroy_command_pool(pool, None);
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct GpuBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: vk::DeviceSize,
}

/// MXFP4 matrix-vector product on GPU: output[row] = dot(packed_row, input).
/// Correctness-first: one invocation per row; optimized tiled versions replace internals later.
pub struct QuantMatvec {
    block_bytes: usize,
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    descriptor_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
}

impl QuantMatvec {
    pub fn new_mxfp4(ctx: &VulkanContext) -> Result<Self> {
        Self::new(ctx, include_bytes!("../shaders/mxfp4_matvec.spv"), 17)
    }

    pub fn new_q8_0(ctx: &VulkanContext) -> Result<Self> {
        Self::new(ctx, include_bytes!("../shaders/q8_0_matvec.spv"), 34)
    }

    pub fn new(ctx: &VulkanContext, spirv: &[u8], block_bytes: usize) -> Result<Self> {
        let words = bytemuck_words(spirv)?;
        let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
        let module = unsafe { ctx.device.create_shader_module(&module_info, None) }
            .map_err(|error| MoefluxError::Backend(format!("shader module failed: {error:?}")))?;
        let bindings = (0..3)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect::<Vec<_>>();
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let descriptor_layout =
            unsafe { ctx.device.create_descriptor_set_layout(&layout_info, None) }.map_err(
                |error| MoefluxError::Backend(format!("descriptor layout failed: {error:?}")),
            )?;
        let push_constant = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(16);
        let layouts = [descriptor_layout];
        let push_constants = [push_constant];
        let pipeline_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&layouts)
            .push_constant_ranges(&push_constants);
        let pipeline_layout = unsafe {
            ctx.device
                .create_pipeline_layout(&pipeline_layout_info, None)
        }
        .map_err(|error| MoefluxError::Backend(format!("pipeline layout failed: {error:?}")))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let pipeline_info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout)];
        let pipeline = unsafe {
            ctx.device
                .create_compute_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
        }
        .map_err(|error| MoefluxError::Backend(format!("pipeline creation failed: {error:?}")))?
        .into_iter()
        .next()
        .ok_or_else(|| MoefluxError::Backend("no compute pipeline created".into()))?;
        unsafe { ctx.device.destroy_shader_module(module, None) };
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(3)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe { ctx.device.create_descriptor_pool(&pool_info, None) }
            .map_err(|error| MoefluxError::Backend(format!("descriptor pool failed: {error:?}")))?;
        Ok(Self {
            block_bytes,
            pipeline,
            pipeline_layout,
            descriptor_layout,
            descriptor_pool,
        })
    }

    /// Execute output = weights x input where weights is packed MXFP4 rows.
    pub fn run(
        &self,
        ctx: &VulkanContext,
        packed_weights: &[u8],
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>> {
        if input.len() % 32 != 0 {
            return Err(MoefluxError::InvalidInput(
                "quantized input length must be a multiple of 32".into(),
            ));
        }
        let row_stride = input.len() / 32 * self.block_bytes;
        if packed_weights.len() != row_stride * rows {
            return Err(MoefluxError::InvalidInput(format!(
                "quantized weights length {} does not match rows {rows} x stride {row_stride}",
                packed_weights.len()
            )));
        }
        let weights_gpu = ctx.upload_buffer(packed_weights, vk::BufferUsageFlags::empty())?;
        let input_bytes = f32_slice_as_bytes(input);
        let input_gpu = ctx.upload_buffer(&input_bytes, vk::BufferUsageFlags::empty())?;
        let output_gpu = ctx.create_buffer((rows * 4).max(4) as u64)?;

        let layouts = [self.descriptor_layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(&layouts);
        let descriptor_set =
            unsafe { ctx.device.allocate_descriptor_sets(&alloc_info) }.map_err(|error| {
                MoefluxError::Backend(format!("descriptor alloc failed: {error:?}"))
            })?[0];
        let buffer_infos = [
            [vk::DescriptorBufferInfo::default()
                .buffer(weights_gpu.buffer)
                .offset(0)
                .range(weights_gpu.size)],
            [vk::DescriptorBufferInfo::default()
                .buffer(input_gpu.buffer)
                .offset(0)
                .range(input_gpu.size)],
            [vk::DescriptorBufferInfo::default()
                .buffer(output_gpu.buffer)
                .offset(0)
                .range(output_gpu.size)],
        ];
        let writes = buffer_infos
            .iter()
            .enumerate()
            .map(|(binding, infos)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(descriptor_set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(infos)
            })
            .collect::<Vec<_>>();
        unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };

        let push = [rows as u32, input.len() as u32, row_stride as u32, 0_u32];
        ctx.run_compute(|command_buffer| unsafe {
            ctx.device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline,
            );
            ctx.device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[descriptor_set],
                &[],
            );
            ctx.device.cmd_push_constants(
                command_buffer,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &push
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            ctx.device
                .cmd_dispatch(command_buffer, rows.div_ceil(64) as u32, 1, 1);
        })?;

        let output_bytes = ctx.read_buffer(&output_gpu, rows * 4)?;
        let output = output_bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("4-byte chunk")))
            .collect();
        ctx.free_buffer(weights_gpu);
        ctx.free_buffer(input_gpu);
        ctx.free_buffer(output_gpu);
        Ok(output)
    }

    pub fn destroy(&self, ctx: &VulkanContext) {
        unsafe {
            ctx.device.destroy_pipeline(self.pipeline, None);
            ctx.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            ctx.device
                .destroy_descriptor_set_layout(self.descriptor_layout, None);
            ctx.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
        }
    }
}

fn bytemuck_words(spirv: &[u8]) -> Result<Vec<u32>> {
    if spirv.len() % 4 != 0 {
        return Err(MoefluxError::InvalidFormat(
            "spirv length is not a multiple of 4".into(),
        ));
    }
    Ok(spirv
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().expect("4-byte chunk")))
        .collect())
}

fn f32_slice_as_bytes(input: &[f32]) -> Vec<u8> {
    input.iter().flat_map(|value| value.to_le_bytes()).collect()
}

/// Persistent quantized matvec: weights uploaded once and reused across calls.
/// This is the residency primitive for dense weights (output head, attention) that
/// must not re-stream from disk every token on memory-constrained targets.
pub struct PersistentMatvec {
    inner: QuantMatvec,
    weights_gpu: GpuBuffer,
    descriptor_set: vk::DescriptorSet,
    rows: usize,
    input_len: usize,
}

impl PersistentMatvec {
    pub fn upload(
        ctx: &VulkanContext,
        quant: QuantKind,
        packed_weights: &[u8],
        rows: usize,
        input_len: usize,
    ) -> Result<Self> {
        let inner = match quant {
            QuantKind::Mxfp4 => QuantMatvec::new_mxfp4(ctx)?,
            QuantKind::Q8_0 => QuantMatvec::new_q8_0(ctx)?,
        };
        let row_stride = input_len / 32 * inner.block_bytes;
        if packed_weights.len() != row_stride * rows {
            return Err(MoefluxError::InvalidInput(format!(
                "persistent weights length {} does not match rows {rows} x stride {row_stride}",
                packed_weights.len()
            )));
        }
        let weights_gpu = ctx.upload_buffer_device_local(packed_weights)?;
        let layouts = [inner.descriptor_layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(inner.descriptor_pool)
            .set_layouts(&layouts);
        let descriptor_set =
            unsafe { ctx.device.allocate_descriptor_sets(&alloc_info) }.map_err(|error| {
                MoefluxError::Backend(format!("descriptor alloc failed: {error:?}"))
            })?[0];
        Ok(Self {
            inner,
            weights_gpu,
            descriptor_set,
            rows,
            input_len,
        })
    }

    /// Execute one matvec against the resident weights. Input upload and output
    /// readback happen per call; weights never move.
    pub fn run(&self, ctx: &VulkanContext, input: &[f32]) -> Result<Vec<f32>> {
        if input.len() != self.input_len {
            return Err(MoefluxError::InvalidInput(format!(
                "input length {} does not match resident matvec width {}",
                input.len(),
                self.input_len
            )));
        }
        let input_bytes = f32_slice_as_bytes(input);
        let input_gpu = ctx.upload_buffer(&input_bytes, vk::BufferUsageFlags::empty())?;
        let output_gpu = ctx.create_buffer((self.rows * 4).max(4) as u64)?;
        let buffer_infos = [
            [vk::DescriptorBufferInfo::default()
                .buffer(self.weights_gpu.buffer)
                .offset(0)
                .range(self.weights_gpu.size)],
            [vk::DescriptorBufferInfo::default()
                .buffer(input_gpu.buffer)
                .offset(0)
                .range(input_gpu.size)],
            [vk::DescriptorBufferInfo::default()
                .buffer(output_gpu.buffer)
                .offset(0)
                .range(output_gpu.size)],
        ];
        let writes = buffer_infos
            .iter()
            .enumerate()
            .map(|(binding, infos)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.descriptor_set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(infos)
            })
            .collect::<Vec<_>>();
        unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
        let push = [
            self.rows as u32,
            self.input_len as u32,
            (self.input_len / 32 * self.inner.block_bytes) as u32,
            0_u32,
        ];
        let push_bytes = push
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        ctx.run_compute(|command_buffer| unsafe {
            ctx.device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.inner.pipeline,
            );
            ctx.device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.inner.pipeline_layout,
                0,
                &[self.descriptor_set],
                &[],
            );
            ctx.device.cmd_push_constants(
                command_buffer,
                self.inner.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &push_bytes,
            );
            ctx.device
                .cmd_dispatch(command_buffer, self.rows.div_ceil(64) as u32, 1, 1);
        })?;
        let output_bytes = ctx.read_buffer(&output_gpu, self.rows * 4)?;
        let output = output_bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("4-byte chunk")))
            .collect();
        ctx.free_buffer(input_gpu);
        ctx.free_buffer(output_gpu);
        Ok(output)
    }

    pub fn destroy(&self, ctx: &VulkanContext) {
        ctx.free_buffer(GpuBuffer {
            buffer: self.weights_gpu.buffer,
            memory: self.weights_gpu.memory,
            size: self.weights_gpu.size,
        });
        self.inner.destroy(ctx);
    }
}

/// A full MoE expert MLP resident in device memory: gate, up and down
/// projections as three persistent matvecs. The gated activation stays on the
/// host (it is only `ffn_len` floats) so the GPU work is exactly the three
/// large quantized matvecs. Biases are applied on the host to match the CPU
/// reference ordering.
pub struct ExpertGpuTriple {
    pub gate: PersistentMatvec,
    pub up: PersistentMatvec,
    pub down: PersistentMatvec,
}

/// Packed inputs for uploading one expert MLP to device memory.
pub struct ExpertGpuTripleSpec<'a> {
    pub quant_gate_up: QuantKind,
    pub quant_down: QuantKind,
    pub gate_weights: &'a [u8],
    pub up_weights: &'a [u8],
    pub down_weights: &'a [u8],
    pub ffn_len: usize,
    pub embedding_len: usize,
}

impl ExpertGpuTriple {
    pub fn upload(ctx: &VulkanContext, spec: &ExpertGpuTripleSpec<'_>) -> Result<Self> {
        Ok(Self {
            gate: PersistentMatvec::upload(
                ctx,
                spec.quant_gate_up,
                spec.gate_weights,
                spec.ffn_len,
                spec.embedding_len,
            )?,
            up: PersistentMatvec::upload(
                ctx,
                spec.quant_gate_up,
                spec.up_weights,
                spec.ffn_len,
                spec.embedding_len,
            )?,
            down: PersistentMatvec::upload(
                ctx,
                spec.quant_down,
                spec.down_weights,
                spec.embedding_len,
                spec.ffn_len,
            )?,
        })
    }

    pub fn vram_bytes(&self) -> u64 {
        self.gate.weights_gpu.size + self.up.weights_gpu.size + self.down.weights_gpu.size
    }

    /// Run the three projections. Returns (gate_out, up_out) then, after the
    /// caller computes the activation, `run_down` produces the expert output.
    pub fn run_gate_up(&self, ctx: &VulkanContext, input: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        Ok((self.gate.run(ctx, input)?, self.up.run(ctx, input)?))
    }

    pub fn run_down(&self, ctx: &VulkanContext, hidden: &[f32]) -> Result<Vec<f32>> {
        self.down.run(ctx, hidden)
    }

    pub fn destroy(&self, ctx: &VulkanContext) {
        self.gate.destroy(ctx);
        self.up.destroy(ctx);
        self.down.destroy(ctx);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuantKind {
    Mxfp4,
    Q8_0,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Xorshift deterministic bytes so the test fixture is reproducible offline.
    fn deterministic_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut state = seed.max(1);
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 32) as u8
            })
            .collect()
    }

    #[test]
    fn mxfp4_gpu_matches_cpu_oracle_when_device_available() {
        let Ok(ctx) = VulkanContext::create() else {
            eprintln!("no vulkan device; skipping");
            return;
        };
        let Ok(matvec) = QuantMatvec::new_mxfp4(&ctx) else {
            eprintln!("pipeline creation unavailable; skipping");
            return;
        };
        let input_len = 2880_usize;
        let rows = 64_usize;
        let row_stride = input_len / 32 * 17;
        // Valid MXFP4 packed weights produced by the reference quantizer, so scale
        // bytes stay in the realistic exponent range of real model tensors.
        let noise = deterministic_bytes(input_len * rows, 0xfeedbeef);
        let mut weights = vec![0_u8; row_stride * rows];
        for row in 0..rows {
            let source = (0..input_len)
                .map(|i| (noise[row * input_len + i] as f32 - 128.0) / 512.0)
                .collect::<Vec<_>>();
            moeflux_kernels::quantize_row_mxfp4_ref(
                &source,
                &mut weights[row * row_stride..(row + 1) * row_stride],
            )
            .expect("reference quantizer");
        }
        let input = (0..input_len)
            .map(|index| ((index * 37 % 101) as f32 - 50.0) / 50.0)
            .collect::<Vec<_>>();
        let gpu = matvec
            .run(&ctx, &weights, &input, rows)
            .expect("gpu matvec must run");
        let cpu = (0..rows)
            .map(|row| {
                moeflux_kernels::dot_mxfp4_f32(
                    &weights[row * row_stride..(row + 1) * row_stride],
                    &input,
                )
                .expect("cpu oracle")
            })
            .collect::<Vec<_>>();
        let mut max_abs_diff = 0.0_f32;
        for (index, (gpu_value, cpu_value)) in gpu.iter().zip(cpu.iter()).enumerate() {
            let diff = (gpu_value - cpu_value).abs();
            max_abs_diff = max_abs_diff.max(diff);
            assert!(
                diff <= 1e-2 || (gpu_value - cpu_value).abs() / cpu_value.abs().max(1.0) < 1e-2,
                "row {index}: gpu {gpu_value} vs cpu {cpu_value}"
            );
        }
        eprintln!("mxfp4 gpu/cpu max abs diff: {max_abs_diff}");
        matvec.destroy(&ctx);
    }

    fn f32_to_fp16_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mantissa = bits & 0x7fffff;
        if exponent <= 0 {
            return sign;
        }
        if exponent >= 31 {
            return sign | 0x7c00;
        }
        sign | ((exponent as u16) << 10) | ((mantissa >> 13) as u16)
    }

    fn quantize_row_q8_0_fixture(input: &[f32], packed: &mut [u8]) {
        for (block_index, source) in input.chunks_exact(32).enumerate() {
            let amax = source
                .iter()
                .fold(0.0_f32, |amax, value| amax.max(value.abs()));
            let scale = amax / 127.0;
            let scale_bits = if scale == 0.0 {
                0_u16
            } else {
                f32_to_fp16_bits(scale)
            };
            let block = &mut packed[block_index * 34..(block_index + 1) * 34];
            block[0] = scale_bits as u8;
            block[1] = (scale_bits >> 8) as u8;
            for (j, value) in source.iter().enumerate() {
                let q = if scale == 0.0 {
                    0
                } else {
                    (value / scale).round().clamp(-127.0, 127.0) as i8
                };
                block[2 + j] = q as u8;
            }
        }
    }

    #[test]
    fn q8_0_gpu_matches_cpu_oracle_when_device_available() {
        let Ok(ctx) = VulkanContext::create() else {
            eprintln!("no vulkan device; skipping");
            return;
        };
        let Ok(matvec) = QuantMatvec::new_q8_0(&ctx) else {
            eprintln!("pipeline creation unavailable; skipping");
            return;
        };
        let input_len = 2880_usize;
        let rows = 64_usize;
        let row_stride = input_len / 32 * 34;
        let noise = deterministic_bytes(input_len * rows, 0x12345678);
        let mut weights = vec![0_u8; row_stride * rows];
        for row in 0..rows {
            let source = (0..input_len)
                .map(|i| (noise[row * input_len + i] as f32 - 128.0) / 256.0)
                .collect::<Vec<_>>();
            quantize_row_q8_0_fixture(
                &source,
                &mut weights[row * row_stride..(row + 1) * row_stride],
            );
        }
        let input = (0..input_len)
            .map(|index| ((index * 53 % 97) as f32 - 48.0) / 48.0)
            .collect::<Vec<_>>();
        let gpu = matvec
            .run(&ctx, &weights, &input, rows)
            .expect("gpu q8 matvec must run");
        let cpu = (0..rows)
            .map(|row| {
                moeflux_kernels::dot_q8_0_f32(
                    &weights[row * row_stride..(row + 1) * row_stride],
                    &input,
                )
                .expect("cpu oracle")
            })
            .collect::<Vec<_>>();
        let mut max_abs_diff = 0.0_f32;
        for (gpu_value, cpu_value) in gpu.iter().zip(cpu.iter()) {
            max_abs_diff = max_abs_diff.max((gpu_value - cpu_value).abs());
        }
        eprintln!("q8_0 gpu/cpu max abs diff: {max_abs_diff}");
        assert!(max_abs_diff < 0.05, "q8 gpu/cpu divergence {max_abs_diff}");
        matvec.destroy(&ctx);
    }
}
