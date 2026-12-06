package app.nslm.chat

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.ApplicationInfo
import android.util.Log
import java.io.File
import org.json.JSONArray
import org.json.JSONObject

/**
 * 偵錯版專用的裝置工具測試入口：讓開發階段可透過廣播驗證 DeviceTools，不經由介面或模型。
 *
 * 此類別只編譯進 debug 建置，並保留 FLAG_DEBUGGABLE 檢查作為第二道保險。
 */
class ToolTestReceiver : BroadcastReceiver() {
  override fun onReceive(context: Context, intent: Intent) {
    if ((context.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) == 0) return
    if (intent.action != ACTION) return

    val name = intent.getStringExtra("name") ?: ""
    val rawArgs = intent.getStringExtra("args") ?: "{}"
    var loggedArgs = rawArgs
    val result = if (name.startsWith("rust:")) {
      // 走完整 Rust 路徑（Toolbox → DeviceHost → JNI → DeviceTools）；載入函式庫或 JNI 綁定失敗時回固定錯誤句型
      val toolName = name.removePrefix("rust:")
      val effectiveArgs = if (toolName == "__turn__") {
        withDefaultModelDir(context, rawArgs)
      } else {
        rawArgs
      }
      loggedArgs = effectiveArgs
      runCatching {
        System.loadLibrary("nslm_app_lib")
        DeviceTools.nativeInit(context.applicationContext ?: context)
        rustTool(toolName, effectiveArgs)
      }.getOrElse { e ->
        val msg = "錯誤：Rust 測試入口不能用：${e.message ?: e::class.java.simpleName}"
        if (toolName == "__turn__") {
          JSONObject()
            .put("tool_table", "")
            .put("reasoning", "")
            .put("content", "")
            .put("finish", "")
            .put("tools", JSONArray())
            .put("error", msg)
            .toString()
        } else {
          msg
        }
      }
    } else if (name == "__supported__") {
      DeviceTools.supported(context)
    } else if (name == "__reminder__") {
      // 測試用：排一個幾秒後的提醒（走和正式提醒同一條路：系統鬧鐘 → ReminderReceiver → 通知），
      // 用來驗證應用程式的行程不在時系統還會不會把它叫起來。注意：會換掉原生端存的提醒清單，應用程式下次開啟時會重新同步。
      val a = runCatching { JSONObject(rawArgs) }.getOrDefault(JSONObject())
      val at = System.currentTimeMillis() + a.optLong("in_seconds", 30) * 1000
      val item = JSONObject().put("id", a.optString("id", "rtest")).put("text", a.optString("text", "測試提醒")).put("at", at).put("repeat", "none")
      Reminders.replace(context.applicationContext, JSONArray().put(item).toString())
      "已排測試提醒 ${item.optString("id")}：${a.optLong("in_seconds", 30)} 秒後"
    } else {
      DeviceTools.run(context, name, rawArgs)
    }
    logChunked("$name $loggedArgs => $result")
    runCatching { setResultData(result) }
  }

  /**
   * `rust:__turn__` 未提供 `model_dir` 時補上預設模型資料夾的絕對路徑，
   * 讓測試廣播不必先手動查應用程式私有目錄路徑。
   */
  private fun withDefaultModelDir(context: Context, args: String): String {
    val obj = runCatching { JSONObject(args) }.getOrNull() ?: return args
    // Android 的 org.json.JSONObject.optString 遇到 JSON null 會回字串 "null"，因此先檢查 isNull
    val missingOrBlank = !obj.has("model_dir") || obj.isNull("model_dir") ||
      (obj.opt("model_dir") as? String)?.isBlank() == true
    if (missingOrBlank) {
      val defaultDir = File(context.dataDir, DEFAULT_MODEL_REL).absolutePath
      obj.put("model_dir", defaultDir)
    }
    return obj.toString()
  }

  /** Android logcat 單筆訊息有長度截斷，超過上限時分段印出以免完整 JSON 被截掉。 */
  private fun logChunked(message: String) {
    if (message.length <= LOG_CHUNK_MAX) {
      Log.i(TAG, message)
      return
    }
    // 預留分段前綴 "[i/n] " 的字元空間，確保送進 Log.i 的每一段都不超過 3000 字元
    val bodyMax = LOG_CHUNK_MAX - 24
    val chunks = ArrayList<String>()
    var start = 0
    while (start < message.length) {
      var end = minOf(start + bodyMax, message.length)
      // 避免把 UTF-16 代理對（例如 emoji）從中間切開
      if (end < message.length && end > start + 1 && Character.isHighSurrogate(message[end - 1])) {
        end -= 1
      }
      chunks.add(message.substring(start, end))
      start = end
    }
    val total = chunks.size
    for (i in chunks.indices) {
      Log.i(TAG, "[${i + 1}/$total] ${chunks[i]}")
    }
  }

  // 直接宣告在 ToolTestReceiver 類別上而非 companion object，讓 JNI 符號維持為
  // Java_app_nslm_chat_ToolTestReceiver_rustTool，避免被編譯到 $Companion 內部類別。
  external fun rustTool(name: String, args: String): String

  companion object {
    const val ACTION = "app.nslm.chat.TOOL_TEST"
    private const val TAG = "NSLMToolTest"
    private const val LOG_CHUNK_MAX = 3000
    private const val DEFAULT_MODEL_REL = "models/NSLM-2-90M-r4"
  }
}
