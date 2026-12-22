// Opens Turnip through libadrenotools and publishes its entry point for ggml-vulkan.
#include <adrenotools/driver.h>
#include <android/log.h>
#include <dlfcn.h>
#include <jni.h>
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <string>

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "PocketPalTurnip", __VA_ARGS__)

extern "C" JNIEXPORT jboolean JNICALL
Java_com_pocketpal_Turnip_nativeInstall(JNIEnv *env, jobject, jstring libDir, jstring tmpDir) {
    const char *lib = env->GetStringUTFChars(libDir, nullptr);
    const char *tmp = env->GetStringUTFChars(tmpDir, nullptr);
    const std::string dir = std::string(lib) + "/";
    void *vk = adrenotools_open_libvulkan(RTLD_NOW | RTLD_LOCAL, ADRENOTOOLS_DRIVER_CUSTOM,
        tmp, dir.c_str(), dir.c_str(), "libvulkan_freedreno.so", nullptr, nullptr);
    env->ReleaseStringUTFChars(libDir, lib);
    env->ReleaseStringUTFChars(tmpDir, tmp);
    if (!vk) { LOG("open failed"); return JNI_FALSE; }

    auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(vk, "vkGetInstanceProcAddr"));
    if (!gipa) return JNI_FALSE;
    auto create = reinterpret_cast<PFN_vkCreateInstance>(gipa(VK_NULL_HANDLE, "vkCreateInstance"));
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (!create || create(&ci, nullptr, &instance) != VK_SUCCESS) { LOG("instance failed"); return JNI_FALSE; }
    auto enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(gipa(instance, "vkEnumeratePhysicalDevices"));
    auto props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(gipa(instance, "vkGetPhysicalDeviceProperties"));
    auto destroy = reinterpret_cast<PFN_vkDestroyInstance>(gipa(instance, "vkDestroyInstance"));
    uint32_t count = 1;
    VkPhysicalDevice device = VK_NULL_HANDLE;
    enumerate(instance, &count, &device);
    bool ok = count > 0 && device;
    if (ok) {
        VkPhysicalDeviceProperties p{};
        props(device, &p);
        LOG("device=%s api=%u.%u", p.deviceName, VK_API_VERSION_MAJOR(p.apiVersion), VK_API_VERSION_MINOR(p.apiVersion));
        ok = p.apiVersion >= VK_API_VERSION_1_2;
    }
    destroy(instance, nullptr);
    if (ok) {
        char value[32];
        snprintf(value, sizeof(value), "%llx", static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(gipa)));
        setenv("POCKETPAL_VK_GIPA", value, 1);
    }
    return ok;
}
