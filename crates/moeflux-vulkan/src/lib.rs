//! Vulkan capability probe and compute backend foundations.
//!
//! Polaris/RX 580 is the primary target: no cooperative matrices, no FP16 arithmetic
//! requirement, no tensor cores. Shaders must be SPIR-V compute with FP32 math only.
//! Every entry point degrades gracefully when no usable device exists.

pub mod compute;

use moeflux_core::{MoefluxError, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VulkanDeviceInfo {
    pub name: String,
    pub device_type: String,
    pub api_version: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub compute_queue_families: Vec<u32>,
    pub memory_heaps: Vec<MemoryHeapInfo>,
    pub device_local_memory_bytes: u64,
    pub max_compute_workgroup_size: [u32; 3],
    pub max_compute_workgroup_invocations: u32,
    pub max_storage_buffer_binding_size: u64,
    pub subgroup_size: Option<u32>,
    pub is_software: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryHeapInfo {
    pub size_bytes: u64,
    pub device_local: bool,
    pub host_visible: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VulkanProbeReport {
    pub vulkan_available: bool,
    pub instance_api_version: Option<String>,
    pub devices: Vec<VulkanDeviceInfo>,
    pub polaris_compatible_devices: Vec<String>,
    pub error: Option<String>,
}

pub fn probe() -> VulkanProbeReport {
    match probe_inner() {
        Ok(report) => report,
        Err(error) => VulkanProbeReport {
            vulkan_available: false,
            instance_api_version: None,
            devices: Vec::new(),
            polaris_compatible_devices: Vec::new(),
            error: Some(error.to_string()),
        },
    }
}

fn version_string(version: u32) -> String {
    format!(
        "{}.{}.{}",
        ash::vk::api_version_major(version),
        ash::vk::api_version_minor(version),
        ash::vk::api_version_patch(version)
    )
}

fn probe_inner() -> Result<VulkanProbeReport> {
    let entry = unsafe { ash::Entry::load() }
        .map_err(|error| MoefluxError::Backend(format!("vulkan loader unavailable: {error}")))?;
    let app_info = ash::vk::ApplicationInfo::default()
        .application_name(c"moeflux-probe")
        .application_version(0)
        .engine_name(c"moeflux")
        .engine_version(0)
        .api_version(ash::vk::API_VERSION_1_1);
    let create_info = ash::vk::InstanceCreateInfo::default().application_info(&app_info);
    let instance = unsafe { entry.create_instance(&create_info, None) }.map_err(|error| {
        MoefluxError::Backend(format!("vulkan instance creation failed: {error:?}"))
    })?;
    let result = probe_devices(&entry, &instance);
    unsafe { instance.destroy_instance(None) };
    result
}

fn probe_devices(entry: &ash::Entry, instance: &ash::Instance) -> Result<VulkanProbeReport> {
    let api = unsafe {
        entry
            .try_enumerate_instance_version()
            .ok()
            .flatten()
            .unwrap_or(ash::vk::API_VERSION_1_0)
    };
    let physical_devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|error| MoefluxError::Backend(format!("device enumeration failed: {error:?}")))?;
    let mut devices = Vec::new();
    for physical in physical_devices {
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let compute_queue_families = queue_families
            .iter()
            .enumerate()
            .filter(|(_, family)| family.queue_flags.contains(ash::vk::QueueFlags::COMPUTE))
            .map(|(index, _)| index as u32)
            .collect::<Vec<_>>();
        let name = unsafe {
            std::ffi::CStr::from_ptr(properties.device_name.as_ptr())
                .to_string_lossy()
                .into_owned()
        };
        let device_type = match properties.device_type {
            ash::vk::PhysicalDeviceType::DISCRETE_GPU => "discrete_gpu",
            ash::vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated_gpu",
            ash::vk::PhysicalDeviceType::CPU => "cpu_software",
            ash::vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual_gpu",
            _ => "other",
        }
        .to_string();
        let heaps = (0..memory.memory_heap_count as usize)
            .map(|index| {
                let heap = memory.memory_heaps[index];
                MemoryHeapInfo {
                    size_bytes: heap.size,
                    device_local: heap.flags.contains(ash::vk::MemoryHeapFlags::DEVICE_LOCAL),
                    host_visible: (0..memory.memory_type_count as usize).any(|t| {
                        memory.memory_types[t].heap_index == index as u32
                            && memory.memory_types[t]
                                .property_flags
                                .contains(ash::vk::MemoryPropertyFlags::HOST_VISIBLE)
                    }),
                }
            })
            .collect::<Vec<_>>();
        let device_local_memory_bytes = heaps
            .iter()
            .filter(|heap| heap.device_local)
            .map(|heap| heap.size_bytes)
            .sum();
        let limits = &properties.limits;
        devices.push(VulkanDeviceInfo {
            is_software: properties.device_type == ash::vk::PhysicalDeviceType::CPU,
            name,
            device_type,
            api_version: version_string(properties.api_version),
            vendor_id: properties.vendor_id,
            device_id: properties.device_id,
            compute_queue_families,
            memory_heaps: heaps,
            device_local_memory_bytes,
            max_compute_workgroup_size: limits.max_compute_work_group_size,
            max_compute_workgroup_invocations: limits.max_compute_work_group_invocations,
            max_storage_buffer_binding_size: limits.max_storage_buffer_range as u64,
            subgroup_size: None,
        });
    }
    let polaris_compatible_devices = devices
        .iter()
        .filter(|device| {
            !device.compute_queue_families.is_empty()
                && device.device_local_memory_bytes >= 6 * 1024 * 1024 * 1024
        })
        .map(|device| device.name.clone())
        .collect();
    Ok(VulkanProbeReport {
        vulkan_available: true,
        instance_api_version: Some(version_string(api)),
        devices,
        polaris_compatible_devices,
        error: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_never_panics() {
        let report = probe();
        if report.vulkan_available {
            assert!(report.error.is_none());
        } else {
            assert!(report.error.is_some());
        }
    }
}
