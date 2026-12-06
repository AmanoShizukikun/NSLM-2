package app.nslm.chat

import android.Manifest
import android.app.Activity
import android.app.AlarmManager
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.os.Build
import android.provider.Settings
import android.webkit.JavascriptInterface
import androidx.core.app.ActivityCompat
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import java.util.Calendar
import org.json.JSONArray
import org.json.JSONObject

class NativeReminders(private val activity: Activity) {
  @JavascriptInterface
  fun sync(json: String) = Reminders.replace(activity.applicationContext, json)

  @JavascriptInterface
  fun notifyAllowed(): Boolean = NotificationManagerCompat.from(activity).areNotificationsEnabled()

  @JavascriptInterface
  fun dismiss(id: String) {
    runCatching { NotificationManagerCompat.from(activity).cancel(Reminders.noteId(id)) }
  }

  @JavascriptInterface
  fun askNotify() {
    activity.runOnUiThread {
      if (Build.VERSION.SDK_INT >= 33) {
        ActivityCompat.requestPermissions(activity, arrayOf(Manifest.permission.POST_NOTIFICATIONS), 7102)
      } else {
        val intent = Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS).putExtra(Settings.EXTRA_APP_PACKAGE, activity.packageName)
        runCatching { activity.startActivity(intent) }
      }
    }
  }
}

object Reminders {
  private const val PREFS = "nslm_reminders"
  private const val KEY = "list"
  private const val CHANNEL = "reminders"
  const val ACTION = "app.nslm.chat.REMINDER"

  fun noteId(id: String): Int = id.hashCode()

  private fun stored(ctx: Context): JSONArray =
    runCatching { JSONArray(ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY, "[]")) }.getOrDefault(JSONArray())

  private fun store(ctx: Context, list: JSONArray) =
    ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(KEY, list.toString()).apply()

  private fun items(list: JSONArray): List<JSONObject> = (0 until list.length()).mapNotNull { list.optJSONObject(it) }

  private fun pending(ctx: Context, item: JSONObject): PendingIntent {
    val id = item.optString("id")
    val intent = Intent(ctx, ReminderReceiver::class.java).setAction(ACTION).putExtra("id", id).putExtra("text", item.optString("text"))
    return PendingIntent.getBroadcast(ctx, id.hashCode(), intent, PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
  }

  fun replace(ctx: Context, json: String) {
    val alarms = ctx.getSystemService(Context.ALARM_SERVICE) as AlarmManager
    for (old in items(stored(ctx))) alarms.cancel(pending(ctx, old))
    val list = runCatching { JSONArray(json) }.getOrDefault(JSONArray())
    store(ctx, list)
    scheduleAll(ctx)
  }

  fun scheduleAll(ctx: Context) {
    for (item in items(stored(ctx))) schedule(ctx, item)
  }

  private fun schedule(ctx: Context, item: JSONObject) {
    val at = item.optLong("at")
    if (item.optString("id").isEmpty() || at <= 0) return
    val alarms = ctx.getSystemService(Context.ALARM_SERVICE) as AlarmManager
    val exact = Build.VERSION.SDK_INT < 31 || alarms.canScheduleExactAlarms()
    if (exact) alarms.setExactAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, at, pending(ctx, item))
    else alarms.setAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, at, pending(ctx, item))
  }

  fun next(at: Long, repeat: String, now: Long): Long? {
    val step = when (repeat) {
      "daily", "weekdays" -> 1
      "weekly" -> 7
      else -> return null
    }
    val c = Calendar.getInstance().apply { timeInMillis = at }
    while (true) {
      c.add(Calendar.DAY_OF_YEAR, step)
      val day = c.get(Calendar.DAY_OF_WEEK)
      if (repeat == "weekdays" && (day == Calendar.SATURDAY || day == Calendar.SUNDAY)) continue
      if (c.timeInMillis > now) return c.timeInMillis
    }
  }

  fun fired(ctx: Context, id: String) {
    val out = JSONArray()
    for (item in items(stored(ctx))) {
      if (item.optString("id") != id) { out.put(item); continue }
      val at = next(item.optLong("at"), item.optString("repeat"), System.currentTimeMillis()) ?: continue
      item.put("at", at)
      out.put(item)
      schedule(ctx, item)
    }
    store(ctx, out)
  }

  fun notify(ctx: Context, id: String, text: String) {
    val manager = ctx.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
    if (Build.VERSION.SDK_INT >= 26) {
      manager.createNotificationChannel(NotificationChannel(CHANNEL, "提醒", NotificationManager.IMPORTANCE_HIGH).apply { description = "設定的提醒到時間了" })
    }
    val open = ctx.packageManager.getLaunchIntentForPackage(ctx.packageName)
    val tap = PendingIntent.getActivity(ctx, 0, open, PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
    val note = NotificationCompat.Builder(ctx, CHANNEL)
      .setSmallIcon(android.R.drawable.ic_popup_reminder)
      .setContentTitle("提醒")
      .setContentText(text)
      .setStyle(NotificationCompat.BigTextStyle().bigText(text))
      .setPriority(NotificationCompat.PRIORITY_HIGH)
      .setCategory(NotificationCompat.CATEGORY_REMINDER)
      .setAutoCancel(true)
      .setContentIntent(tap)
      .build()
    runCatching { manager.notify(noteId(id), note) }
  }
}

class ReminderReceiver : BroadcastReceiver() {
  override fun onReceive(ctx: Context, intent: Intent) {
    if (intent.action == Intent.ACTION_BOOT_COMPLETED) {
      Reminders.scheduleAll(ctx)
      return
    }
    if (intent.action != Reminders.ACTION) return
    val id = intent.getStringExtra("id") ?: return
    Reminders.notify(ctx, id, intent.getStringExtra("text") ?: "時間到了")
    Reminders.fired(ctx, id)
  }
}
