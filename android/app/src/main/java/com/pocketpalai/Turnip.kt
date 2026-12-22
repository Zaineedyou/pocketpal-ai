package com.pocketpal

import android.content.Context
import android.util.Log
import java.io.File

/** Opt-in Turnip for Adreno. If a start crashes inside the driver, it stays off until the next update. */
object Turnip {
  private external fun nativeInstall(libDir: String, tmpDir: String): Boolean

  fun install(context: Context) {
    if (!File("/dev/kgsl-3d0").exists()) return
    val stamp = context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime
    val pending = File(context.filesDir, "turnip-pending-$stamp")
    if (pending.exists()) {
      Log.w("PocketPalTurnip", "previous start crashed, using the system driver")
      return
    }
    try {
      pending.createNewFile()
      System.loadLibrary("pocketpal_turnip")
      val ok = nativeInstall(context.applicationInfo.nativeLibraryDir, context.cacheDir.path)
      Log.i("PocketPalTurnip", "installed=$ok")
      pending.delete()
    } catch (e: Throwable) {
      Log.w("PocketPalTurnip", "install failed", e)
      pending.delete()
    }
  }
}
