package app.nslm.chat

import android.graphics.Color
import android.os.Bundle
import android.view.View
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat

class MainActivity : TauriActivity() {
  override fun onCreate(savedInstanceState: Bundle?) {
    // 介面預設是深色：系統列用淺色的圖示
    enableEdgeToEdge(SystemBarStyle.dark(Color.TRANSPARENT), SystemBarStyle.dark(Color.TRANSPARENT))
    super.onCreate(savedInstanceState)
    // 畫面會延伸到系統列底下（Android 15 起強制）。把狀態列、導覽列、瀏海、螢幕鍵盤佔的地方留成邊距：
    // 網頁介面不會被蓋住，鍵盤出來時輸入框跟著往上。邊距的底色和介面的深色背景相同。
    // Android 10 以前要在 AndroidManifest 寫 windowSoftInputMode="adjustResize"，系統才會回報鍵盤佔的高度
    // （沒寫的話鍵盤會直接蓋住輸入框；2026-11-23 在 ZenFone 5Z／Android 10 上實測到）。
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
}
