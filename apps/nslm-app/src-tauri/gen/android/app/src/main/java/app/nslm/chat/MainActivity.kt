package app.nslm.chat

import android.graphics.Color
import android.os.Bundle
import android.view.View
import android.webkit.WebView
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat

class MainActivity : TauriActivity() {
  override fun onCreate(savedInstanceState: Bundle?) {
    enableEdgeToEdge(SystemBarStyle.dark(Color.TRANSPARENT), SystemBarStyle.dark(Color.TRANSPARENT))
    super.onCreate(savedInstanceState)
    runCatching { DeviceTools.nativeInit(applicationContext) }
    val content = findViewById<View>(android.R.id.content)
    content.setBackgroundColor(Color.parseColor("#1C1921"))
    ViewCompat.setOnApplyWindowInsetsListener(content) { v, insets ->
      val area = insets.getInsets(
        WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout() or WindowInsetsCompat.Type.ime()
      )
      v.setPadding(area.left, area.top, area.right, area.bottom)
      WindowInsetsCompat.CONSUMED
    }
  }

  private var speech: NativeSpeech? = null

  override fun onWebViewCreate(webView: WebView) {
    super.onWebViewCreate(webView)
    speech = NativeSpeech(this, webView).also { webView.addJavascriptInterface(it, "NSLMNative") }
    webView.addJavascriptInterface(NativeReminders(this), "NSLMReminders")
  }

  override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<String>, grantResults: IntArray) {
    super.onRequestPermissionsResult(requestCode, permissions, grantResults)
    speech?.onPermissionResult(requestCode, grantResults)
  }

  override fun onDestroy() {
    speech?.shutdown()
    speech = null
    super.onDestroy()
  }
}
