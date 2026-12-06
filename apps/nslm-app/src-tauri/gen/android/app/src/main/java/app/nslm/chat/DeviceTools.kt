package app.nslm.chat

import android.annotation.SuppressLint
import android.app.NotificationManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.AudioManager
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.BatteryManager
import android.os.Handler
import android.os.HandlerThread
import java.util.concurrent.TimeUnit
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock
import kotlin.math.roundToInt
import org.json.JSONArray
import org.json.JSONObject
import org.json.JSONTokener

object DeviceTools {
  private const val TORCH_TOTAL_BUDGET_MS = 2500L
  private const val TORCH_LOCK_WAIT_MS = 500L
  private const val TORCH_INIT_WAIT_MS = 300L
  private const val TORCH_CONFIRM_WAIT_MS = 1000L

  private sealed class TorchProbe {
    class Found(val cameraId: String) : TorchProbe()
    object NotPresent : TorchProbe()
    object Failed : TorchProbe()
  }

  private val torchOpLock = ReentrantLock()
  private val torchStateLock = ReentrantLock()
  private val torchStateChanged = torchStateLock.newCondition()
  private var torchRegistered = false
  private var torchThread: HandlerThread? = null
  private val torchStates = mutableMapOf<String, Boolean?>()
  private val torchKnown = mutableSetOf<String>()

  private val torchCallback = object : CameraManager.TorchCallback() {
    override fun onTorchModeChanged(cameraId: String, enabled: Boolean) {
      torchStateLock.withLock {
        torchStates[cameraId] = enabled
        torchKnown.add(cameraId)
        torchStateChanged.signalAll()
      }
    }

    override fun onTorchModeUnavailable(cameraId: String) {
      torchStateLock.withLock {
        torchStates[cameraId] = null
        torchKnown.add(cameraId)
        torchStateChanged.signalAll()
      }
    }
  }

  @JvmStatic
  external fun nativeInit(ctx: Context)

  @JvmStatic
  fun run(ctx: Context, name: String, argsJson: String): String {
    val appCtx = runCatching { ctx.applicationContext }.getOrNull() ?: ctx
    return when (name) {
      "device_status" -> {
        val args = parseArgs(argsJson) ?: return "錯誤：參數格式不對"
        runCatching { deviceStatus(appCtx, args) }.getOrDefault("錯誤：裝置狀態現在讀不到")
      }
      "flashlight_set" -> {
        val args = parseArgs(argsJson) ?: return "錯誤：參數格式不對"
        runCatching { flashlightSet(appCtx, args) }.getOrDefault("錯誤：相機正在使用，手電筒現在不能控制")
      }
      "volume_set" -> {
        val args = parseArgs(argsJson) ?: return "錯誤：參數格式不對"
        runCatching { volumeSet(appCtx, args) }.getOrDefault("錯誤：音量現在不能調")
      }
      else -> "錯誤：沒有 $name 這個工具"
    }
  }

  @JvmStatic
  fun supported(ctx: Context): String {
    val appCtx = runCatching { ctx.applicationContext }.getOrNull() ?: ctx
    val cm = try {
      appCtx.getSystemService(Context.CAMERA_SERVICE) as? CameraManager
    } catch (_: Throwable) {
      return ""
    }
    val hasTorch = if (cm == null) {
      false
    } else {
      when (probeTorchCamera(cm)) {
        is TorchProbe.Found -> true
        TorchProbe.NotPresent -> false
        TorchProbe.Failed -> return ""
      }
    }
    val list = JSONArray()
    list.put("device_status")
    if (hasTorch) list.put("flashlight_set")
    list.put("volume_set")
    return list.toString()
  }

  private fun parseArgs(argsJson: String): JSONObject? {
    val trimmed = argsJson.trim()
    if (!trimmed.startsWith("{") || !trimmed.endsWith("}")) return null
    return runCatching {
      val tokener = JSONTokener(trimmed)
      val value = tokener.nextValue() as? JSONObject
      if (value != null && !tokener.more()) value else null
    }.getOrNull()
  }

  private fun deviceStatus(ctx: Context, args: JSONObject): String {
    val scope = if (!args.has("scope")) {
      "all"
    } else {
      if (args.isNull("scope")) return "錯誤：scope 只能是 all、battery、audio、network"
      val raw = args.opt("scope")
      if (raw is String) raw else return "錯誤：scope 只能是 all、battery、audio、network"
    }
    return when (scope) {
      "all" -> listOf(batteryStatus(ctx), volumeStatus(ctx), networkStatus(ctx), dndStatus(ctx)).joinToString("｜")
      "battery" -> batteryStatus(ctx)
      "audio" -> "${volumeStatus(ctx)}｜${dndStatus(ctx)}"
      "network" -> networkStatus(ctx)
      else -> "錯誤：scope 只能是 all、battery、audio、network"
    }
  }

  private fun batteryStatus(ctx: Context): String {
    return try {
      val intent = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        ?: return "電量：讀不到"
      val level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
      val scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, -1)
      if (level < 0 || scale <= 0) return "電量：讀不到"
      val pct = ((level * 100.0) / scale).roundToInt().coerceIn(0, 100)
      val status = intent.getIntExtra(BatteryManager.EXTRA_STATUS, -1)
      val plugged = intent.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0)
      val charging = status == BatteryManager.BATTERY_STATUS_CHARGING ||
        (status == BatteryManager.BATTERY_STATUS_FULL && plugged != 0)
      if (charging) "電量 ${pct}%，充電中" else "電量 ${pct}%，沒有在充電"
    } catch (_: Throwable) {
      "電量：讀不到"
    }
  }

  private fun volumeStatus(ctx: Context): String {
    return try {
      val am = ctx.getSystemService(Context.AUDIO_SERVICE) as? AudioManager
        ?: return "媒體音量：讀不到"
      val cur = am.getStreamVolume(AudioManager.STREAM_MUSIC)
      val max = am.getStreamMaxVolume(AudioManager.STREAM_MUSIC)
      if (max <= 0 || cur < 0) return "媒體音量：讀不到"
      val pct = ((cur.toDouble() / max.toDouble()) * 100.0).roundToInt().coerceIn(0, 100)
      "媒體音量 ${pct}%"
    } catch (_: Throwable) {
      "媒體音量：讀不到"
    }
  }

  @SuppressLint("MissingPermission")
  private fun networkStatus(ctx: Context): String {
    return try {
      val cm = ctx.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
        ?: return "網路：讀不到"
      val network = cm.activeNetwork ?: return "網路：沒有連線"
      val caps = cm.getNetworkCapabilities(network) ?: return "網路：沒有連線"
      if (!caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)) {
        return "網路：沒有連線"
      }
      when {
        caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) -> "網路：Wi-Fi"
        caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) -> "網路：行動網路"
        caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET) -> "網路：有線"
        else -> "網路：其他"
      }
    } catch (_: Throwable) {
      "網路：讀不到"
    }
  }

  private fun dndStatus(ctx: Context): String {
    return try {
      val nm = ctx.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager
        ?: return "勿擾：讀不到"
      when (nm.currentInterruptionFilter) {
        NotificationManager.INTERRUPTION_FILTER_ALL -> "勿擾：關"
        NotificationManager.INTERRUPTION_FILTER_PRIORITY,
        NotificationManager.INTERRUPTION_FILTER_NONE,
        NotificationManager.INTERRUPTION_FILTER_ALARMS -> "勿擾：開"
        else -> "勿擾：讀不到"
      }
    } catch (_: Throwable) {
      "勿擾：讀不到"
    }
  }

  private fun flashlightSet(ctx: Context, args: JSONObject): String {
    val deadlineNanos = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(TORCH_TOTAL_BUDGET_MS)
    val on = if (args.has("on") && !args.isNull("on")) args.opt("on") as? Boolean else null
    if (on == null) return "錯誤：on 要是 true 或 false"

    val cm = try {
      ctx.getSystemService(Context.CAMERA_SERVICE) as? CameraManager
    } catch (_: Throwable) {
      return "錯誤：相機正在使用，手電筒現在不能控制"
    } ?: return "錯誤：這台裝置沒有手電筒"

    val cameraId = when (val probe = probeTorchCamera(cm)) {
      is TorchProbe.Found -> probe.cameraId
      TorchProbe.NotPresent -> return "錯誤：這台裝置沒有手電筒"
      TorchProbe.Failed -> return "錯誤：相機正在使用，手電筒現在不能控制"
    }

    val acquired = try {
      torchOpLock.tryLock(minOf(TORCH_LOCK_WAIT_MS, remainingMs(deadlineNanos)), TimeUnit.MILLISECONDS)
    } catch (_: InterruptedException) {
      Thread.currentThread().interrupt()
      false
    }
    if (!acquired) return "錯誤：相機正在使用，手電筒現在不能控制"

    try {
      ensureTorchCallback(cm, cameraId, minOf(TORCH_INIT_WAIT_MS, remainingMs(deadlineNanos)))
      val wasAlreadySame = torchStateLock.withLock {
        cameraId in torchKnown && torchStates[cameraId] == on
      }
      try {
        cm.setTorchMode(cameraId, on)
      } catch (_: IllegalArgumentException) {
        return "錯誤：這台裝置沒有手電筒"
      } catch (_: CameraAccessException) {
        return "錯誤：相機正在使用，手電筒現在不能控制"
      } catch (_: Throwable) {
        return "錯誤：相機正在使用，手電筒現在不能控制"
      }
      val confirmed = awaitTorch(minOf(TORCH_CONFIRM_WAIT_MS, remainingMs(deadlineNanos))) {
        torchStates[cameraId] == on
      }
      if (!confirmed) {
        return "錯誤：相機正在使用，手電筒現在不能控制"
      }
      return if (wasAlreadySame) {
        if (on) "手電筒本來就是開的" else "手電筒本來就是關的"
      } else {
        if (on) "手電筒已開啟" else "手電筒已關閉"
      }
    } finally {
      torchOpLock.unlock()
    }
  }

  private fun probeTorchCamera(cm: CameraManager): TorchProbe {
    val ids = try {
      cm.cameraIdList
    } catch (_: Throwable) {
      return TorchProbe.Failed
    }
    var fallback: String? = null
    for (id in ids) {
      val chars = try {
        cm.getCameraCharacteristics(id)
      } catch (_: Throwable) {
        return TorchProbe.Failed
      }
      if (chars.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) != true) continue
      if (chars.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK) {
        return TorchProbe.Found(id)
      }
      if (fallback == null) fallback = id
    }
    return if (fallback != null) TorchProbe.Found(fallback) else TorchProbe.NotPresent
  }

  private fun ensureTorchCallback(cm: CameraManager, cameraId: String, waitMs: Long) {
    val justRegistered = if (!torchRegistered) {
      val thread = torchThread ?: HandlerThread("nslm-torch").apply { start() }.also { torchThread = it }
      val ok = runCatching {
        cm.registerTorchCallback(torchCallback, Handler(thread.looper))
      }.isSuccess
      if (ok) {
        torchRegistered = true
        true
      } else {
        false
      }
    } else {
      false
    }
    if (justRegistered) {
      awaitTorch(waitMs) { cameraId in torchKnown }
    }
  }

  private fun remainingMs(deadlineNanos: Long): Long {
    val left = deadlineNanos - System.nanoTime()
    return if (left <= 0L) 0L else TimeUnit.NANOSECONDS.toMillis(left)
  }

  private fun awaitTorch(timeoutMs: Long, predicate: () -> Boolean): Boolean {
    var remainingNanos = TimeUnit.MILLISECONDS.toNanos(timeoutMs.coerceAtLeast(0L))
    torchStateLock.withLock {
      while (!predicate() && remainingNanos > 0L) {
        remainingNanos = try {
          torchStateChanged.awaitNanos(remainingNanos)
        } catch (_: InterruptedException) {
          Thread.currentThread().interrupt()
          return predicate()
        }
      }
      return predicate()
    }
  }

  private fun parseIntArg(raw: Any?): Long? = when (raw) {
    is Int -> raw.toLong()
    is Long -> raw
    is String -> {
      if (raw.length in 1..6 && raw.all { it <= '\u007F' }) {
        val digits = if (raw.startsWith("-")) raw.substring(1) else raw
        if (digits.isNotEmpty() && digits.all { it in '0'..'9' }) raw.toLongOrNull() else null
      } else {
        null
      }
    }
    else -> null
  }

  private fun volumeSet(ctx: Context, args: JSONObject): String {
    val hasLevel = args.has("level") && !args.isNull("level")
    val hasDelta = args.has("delta") && !args.isNull("delta")
    if (hasLevel == hasDelta) {
      return "錯誤：level 和 delta 要給一個，而且只能給一個"
    }
    val raw = if (hasLevel) args.opt("level") else args.opt("delta")
    val valueLong = parseIntArg(raw)
      ?: return if (hasLevel) "錯誤：level 要是整數" else "錯誤：delta 要是整數"
    if (hasLevel && (valueLong < 0L || valueLong > 100L)) {
      return "錯誤：level 要在 0 到 100 之間"
    }
    if (hasDelta && (valueLong == 0L || valueLong < -100L || valueLong > 100L)) {
      return "錯誤：delta 要在 -100 到 100 之間，而且不能是 0"
    }
    val value = valueLong.toInt()
    return try {
      val am = ctx.getSystemService(Context.AUDIO_SERVICE) as? AudioManager
        ?: return "錯誤：音量現在不能調"
      if (am.isVolumeFixed) {
        return "錯誤：這台裝置的音量是固定的，不能調"
      }
      val max = am.getStreamMaxVolume(AudioManager.STREAM_MUSIC)
      if (max <= 0) {
        return "錯誤：音量現在不能調"
      }
      val targetIndex = if (hasLevel) {
        ((value / 100.0) * max).roundToInt().coerceIn(0, max)
      } else {
        val curIndex = am.getStreamVolume(AudioManager.STREAM_MUSIC).coerceIn(0, max)
        val curPct = ((curIndex.toDouble() / max.toDouble()) * 100.0).roundToInt().coerceIn(0, 100)
        val targetPct = (curPct + value).coerceIn(0, 100)
        val idx = ((targetPct / 100.0) * max).roundToInt().coerceIn(0, max)
        if (idx == curIndex) {
          if (value > 0) minOf(max, idx + 1) else maxOf(0, idx - 1)
        } else {
          idx
        }
      }
      am.setStreamVolume(AudioManager.STREAM_MUSIC, targetIndex, 0)
      val actualIndex = am.getStreamVolume(AudioManager.STREAM_MUSIC)
      val actualPct = ((actualIndex.toDouble() / max.toDouble()) * 100.0).roundToInt().coerceIn(0, 100)
      if (actualIndex == targetIndex) {
        "音量已調到 ${actualPct}%"
      } else {
        "錯誤：音量沒有改變，現在是 ${actualPct}%"
      }
    } catch (_: SecurityException) {
      "錯誤：系統不允許調音量（勿擾模式可能開著）"
    } catch (_: Throwable) {
      "錯誤：音量現在不能調"
    }
  }
}
