#include "vulkan_capabilities.h"

#include <dlfcn.h>
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <vector>

namespace {

struct VulkanQuery {
    void *loader = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    PFN_vkDestroyInstance destroy = nullptr;
    ~VulkanQuery() {
        if (instance && destroy) destroy(instance, nullptr);
        if (loader) dlclose(loader);
    }
};

std::string quoted(const char *value) {
    std::ostringstream out;
    out << '"';
    for (const unsigned char c : std::string(value ? value : "")) {
        if (c == '"' || c == '\\') out << '\\' << static_cast<char>(c);
        else if (c < 0x20) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(c) << std::dec;
        else out << static_cast<char>(c);
    }
    out << '"';
    return out.str();
}

std::string version(uint32_t value) {
    return std::to_string(VK_API_VERSION_MAJOR(value)) + "." +
           std::to_string(VK_API_VERSION_MINOR(value)) + "." +
           std::to_string(VK_API_VERSION_PATCH(value));
}

std::string unavailable(bool loader, const char *reason) {
    return std::string("{\"loaderAvailable\":") + (loader ? "true" : "false") +
           ",\"available\":false,\"reason\":" + quoted(reason) + ",\"devices\":[]}";
}

} // namespace

std::string pocketpal_vulkan_capabilities_json() {
    VulkanQuery query;
    try {
        query.loader = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!query.loader) return unavailable(false, "loader_unavailable");
        auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(query.loader, "vkGetInstanceProcAddr"));
        if (const char *pp = getenv("POCKETPAL_VK_GIPA")) {
            gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(std::strtoull(pp, nullptr, 16));
        }
        if (!gipa) return unavailable(true, "get_instance_proc_addr_unavailable");
        const auto enumerateVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(gipa(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
        uint32_t loaderVersion = VK_API_VERSION_1_0;
        if (!enumerateVersion || enumerateVersion(&loaderVersion) != VK_SUCCESS || loaderVersion < VK_API_VERSION_1_2) {
            return unavailable(true, "vulkan_1_2_required");
        }
        const auto create = reinterpret_cast<PFN_vkCreateInstance>(gipa(VK_NULL_HANDLE, "vkCreateInstance"));
        if (!create) return unavailable(true, "create_instance_unavailable");
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "PocketPal Vulkan diagnostics";
        app.apiVersion = std::min(loaderVersion, uint32_t(VK_API_VERSION_1_3));
        VkInstanceCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ci.pApplicationInfo = &app;
        if (create(&ci, nullptr, &query.instance) != VK_SUCCESS) return unavailable(true, "instance_creation_failed");
        query.destroy = reinterpret_cast<PFN_vkDestroyInstance>(gipa(query.instance, "vkDestroyInstance"));
        const auto enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(gipa(query.instance, "vkEnumeratePhysicalDevices"));
        const auto getProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(gipa(query.instance, "vkGetPhysicalDeviceProperties"));
        const auto getProperties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(gipa(query.instance, "vkGetPhysicalDeviceProperties2"));
        const auto getFeatures2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(gipa(query.instance, "vkGetPhysicalDeviceFeatures2"));
        const auto getQueues = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(gipa(query.instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
        const auto getExtensions = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(gipa(query.instance, "vkEnumerateDeviceExtensionProperties"));
        if (!query.destroy || !enumerate || !getProperties || !getProperties2 || !getFeatures2 || !getQueues) {
            return unavailable(true, "required_instance_function_unavailable");
        }
        uint32_t count = 0;
        if (enumerate(query.instance, &count, nullptr) != VK_SUCCESS || !count || count > 16) return unavailable(true, "physical_device_enumeration_failed");
        std::vector<VkPhysicalDevice> devices(count);
        if (enumerate(query.instance, &count, devices.data()) != VK_SUCCESS) return unavailable(true, "physical_device_enumeration_failed");
        std::ostringstream json;
        json << std::boolalpha;
        bool available = false;
        for (uint32_t i = 0; i < count; ++i) {
            VkPhysicalDeviceProperties props{};
            getProperties(devices[i], &props);
            uint32_t queueCount = 0;
            getQueues(devices[i], &queueCount, nullptr);
            if (queueCount > 256) return unavailable(true, "invalid_queue_count");
            std::vector<VkQueueFamilyProperties> queues(queueCount);
            if (queueCount) getQueues(devices[i], &queueCount, queues.data());
            int computeFamily = -1;
            for (uint32_t q = 0; q < queueCount; ++q) {
                if (queues[q].queueCount && (queues[q].queueFlags & VK_QUEUE_COMPUTE_BIT)) { computeFamily = int(q); break; }
            }
            VkPhysicalDeviceVulkan11Features f11{};
            f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
            VkPhysicalDeviceVulkan12Features f12{};
            f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
            VkPhysicalDeviceShaderIntegerDotProductFeatures dot{};
            dot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
            bool dotQueried = props.apiVersion >= VK_API_VERSION_1_3;
            if (!dotQueried && getExtensions) {
                uint32_t n = 0;
                if (getExtensions(devices[i], nullptr, &n, nullptr) == VK_SUCCESS && n <= 4096) {
                    std::vector<VkExtensionProperties> extensions(n);
                    if (getExtensions(devices[i], nullptr, &n, extensions.data()) == VK_SUCCESS) {
                        for (const auto &ext : extensions) if (std::string(ext.extensionName) == VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME) dotQueried = true;
                    }
                }
            }
            VkPhysicalDeviceSubgroupProperties subgroup{};
            subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceDriverProperties driver{};
            driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
            if (props.apiVersion >= VK_API_VERSION_1_2) {
                f11.pNext = &f12;
                f12.pNext = dotQueried ? &dot : nullptr;
                VkPhysicalDeviceFeatures2 features{};
                features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                features.pNext = &f11;
                getFeatures2(devices[i], &features);
                subgroup.pNext = &driver;
                VkPhysicalDeviceProperties2 properties{};
                properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                properties.pNext = &subgroup;
                getProperties2(devices[i], &properties);
            }
            const bool gpu = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
            available = available || (gpu && computeFamily >= 0 && props.apiVersion >= VK_API_VERSION_1_2 && f11.storageBuffer16BitAccess);
            if (i) json << ',';
            json << "{\"name\":" << quoted(props.deviceName)
                 << ",\"apiVersion\":" << quoted(version(props.apiVersion).c_str())
                 << ",\"vendorId\":" << props.vendorID << ",\"deviceId\":" << props.deviceID
                 << ",\"driverVersion\":" << props.driverVersion
                 << ",\"driverName\":" << quoted(driver.driverName) << ",\"driverInfo\":" << quoted(driver.driverInfo)
                 << ",\"computeQueue\":" << (computeFamily >= 0) << ",\"computeQueueFamily\":" << computeFamily
                 << ",\"fp16\":" << bool(f12.shaderFloat16) << ",\"int8\":" << bool(f12.shaderInt8)
                 << ",\"integerDotProduct\":" << bool(dot.shaderIntegerDotProduct) << ",\"integerDotProductQueried\":" << dotQueried
                 << ",\"subgroupSize\":" << subgroup.subgroupSize
                 << ",\"bufferDeviceAddress\":" << bool(f12.bufferDeviceAddress)
                 << ",\"scalarBlockLayout\":" << bool(f12.scalarBlockLayout)
                 << ",\"storageBuffer16BitAccess\":" << bool(f11.storageBuffer16BitAccess) << '}';
        }
        return std::string("{\"loaderAvailable\":true,\"available\":") + (available ? "true" : "false") +
               ",\"reason\":" + quoted(available ? "" : "no_compatible_compute_device") +
               ",\"instanceApiVersion\":" + quoted(version(app.apiVersion).c_str()) + ",\"devices\":[" + json.str() + "]}";
    } catch (...) {
        return unavailable(query.loader != nullptr, "native_query_failed");
    }
}
