package app.nslm.chat

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.AudioEffect
import android.media.audiofx.NoiseSuppressor
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.ParcelFileDescriptor
import android.util.Log
import java.io.OutputStream
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.math.max
import kotlin.math.sqrt
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.webkit.JavascriptInterface
import android.webkit.WebView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import org.json.JSONObject
import java.util.Locale

class NativeSpeech(private val activity: Activity, private val webView: WebView) {
  private val main = Handler(Looper.getMainLooper())
  @Volatile private var ttsReady = false
  @Volatile private var volume = 1f
  private var tts: TextToSpeech? = null
  private var recognizer: SpeechRecognizer? = null
  private var pendingLang: String? = null

  init {
    tts = TextToSpeech(activity.applicationContext) { status ->
      val t = tts
      if (status == TextToSpeech.SUCCESS && t != null) {
        val voice = listOf(Locale.TAIWAN, Locale.CHINESE, Locale.SIMPLIFIED_CHINESE)
          .firstOrNull { t.isLanguageAvailable(it) >= TextToSpeech.LANG_AVAILABLE }
        if (voice != null) {
          t.language = voice
          t.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(id: String?) = emit("tts-start", JSONObject.quote(id ?: ""))
            override fun onDone(id: String?) = ttsEnd(id, true)
            @Deprecated("Deprecated in Java")
            override fun onError(id: String?) = ttsEnd(id, false)
            override fun onError(id: String?, code: Int) = ttsEnd(id, false)
            override fun onStop(id: String?, interrupted: Boolean) = ttsEnd(id, false)
          })
          ttsReady = true
        }
      }
    }
  }

  private fun emit(kind: String, json: String) {
    main.post { webView.evaluateJavascript("window.__nslmSpeech&&window.__nslmSpeech(${JSONObject.quote(kind)},$json)", null) }
  }

  private fun ttsEnd(id: String?, ok: Boolean) = emit("tts-end", JSONObject().put("id", id ?: "").put("ok", ok).toString())

  private fun sttError(message: String, fatal: Boolean) =
    emit("stt-error", JSONObject().put("message", message).put("fatal", fatal).toString())

  @JavascriptInterface
  fun ttsAvailable(): Boolean = ttsReady

  @JavascriptInterface
  fun ttsVolume(value: Float) {
    volume = value.coerceIn(0f, 1f)
  }

  @JavascriptInterface
  fun ttsSpeak(id: String, text: String) {
    val t = tts
    val body = text.take(TextToSpeech.getMaxSpeechInputLength())
    val params = Bundle().apply { putFloat(TextToSpeech.Engine.KEY_PARAM_VOLUME, volume) }
    if (!ttsReady || t == null || t.speak(body, TextToSpeech.QUEUE_FLUSH, params, id) != TextToSpeech.SUCCESS) ttsEnd(id, false)
  }

  @JavascriptInterface
  fun ttsStop() {
    tts?.stop()
  }

  @JavascriptInterface
  fun sttAvailable(): Boolean = SpeechRecognizer.isRecognitionAvailable(activity)

  @JavascriptInterface
  fun sttStart(lang: String) {
    main.post {
      if (ContextCompat.checkSelfPermission(activity, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
        pendingLang = lang
        ActivityCompat.requestPermissions(activity, arrayOf(Manifest.permission.RECORD_AUDIO), REQUEST_MIC)
      } else {
        listen(lang)
      }
    }
  }

  @JavascriptInterface
  fun sttStop() {
    main.post { recognizer?.cancel() }
  }

  fun onPermissionResult(requestCode: Int, grantResults: IntArray) {
    if (requestCode != REQUEST_MIC) return
    val granted = grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED
    val lang = pendingLang
    pendingLang = null
    val micLang = pendingMic
    pendingMic = null
    if (micLang != null) {
      if (granted) startMic(micLang) else micError("沒有麥克風權限：再按一次麥克風並選「允許」；系統不再詢問時，到系統設定開啟", true)
      return
    }
    if (lang != null && granted) listen(lang)
    else sttError("沒有麥克風權限：再按一次麥克風並選「允許」；系統不再詢問時，到系統設定開啟", true)
  }

  private var mic: MicSession? = null
  private var pendingMic: String? = null
  @Volatile private var micUnsupported = false

  private fun micError(message: String, fatal: Boolean) =
    emit("mic-error", JSONObject().put("message", message).put("fatal", fatal).toString())

  @JavascriptInterface
  fun micSupported(): Boolean = PIPE_STT_WORKS && Build.VERSION.SDK_INT >= 33 && !micUnsupported && SpeechRecognizer.isRecognitionAvailable(activity)

  private var seg: SpeechRecognizer? = null

  @JavascriptInterface
  fun segOpen(lang: String, minMs: Int) { segOpenAs(lang, minMs, "min") }

  @JavascriptInterface
  fun segOpenAs(lang: String, minMs: Int, type: String) { main.post { segType = type; startSeg(lang, minMs) } }
  private var segType = "min"

  @JavascriptInterface
  fun segClose() { main.post { seg?.cancel(); seg?.destroy(); seg = null; Log.i(TAG, "seg close") } }

  private fun startSeg(lang: String, minMs: Int) {
    if (Build.VERSION.SDK_INT < 33) { emit("seg-error", "-1"); return }
    seg?.destroy(); seg = null
    val onDev = segType.contains("ondevice") && SpeechRecognizer.isOnDeviceRecognitionAvailable(activity)
    val r = (if (onDev) SpeechRecognizer.createOnDeviceSpeechRecognizer(activity) else SpeechRecognizer.createSpeechRecognizer(activity)).also { seg = it }
    r.setRecognitionListener(object : RecognitionListener {
      override fun onReadyForSpeech(params: Bundle?) {
        val am = activity.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        Log.i(TAG, "seg ready, active recordings ${am.activeRecordingConfigurations.size}")
        emit("seg-ready", "true")
      }
      override fun onBeginningOfSpeech() {}
      override fun onRmsChanged(rmsdB: Float) {}
      override fun onBufferReceived(buffer: ByteArray?) {}
      override fun onEndOfSpeech() {}
      override fun onEvent(eventType: Int, params: Bundle?) {}
      override fun onPartialResults(partialResults: Bundle?) { emit("seg-partial", JSONObject.quote(best(partialResults))) }
      override fun onSegmentResults(segmentResults: Bundle) {
        val text = best(segmentResults)
        Log.i(TAG, "seg segment (${text.length} chars)")
        emit("seg-final", JSONObject.quote(text))
      }
      override fun onEndOfSegmentedSession() { Log.i(TAG, "seg end of session"); emit("seg-end", "true") }
      override fun onResults(results: Bundle?) {
        val text = best(results)
        Log.i(TAG, "seg results (${text.length} chars)")
        emit("seg-final", JSONObject.quote(text)); emit("seg-end", "true")
      }
      override fun onError(error: Int) { Log.i(TAG, "seg error $error"); emit("seg-error", error.toString()) }
    })
    r.startListening(Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
      putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
      putExtra(RecognizerIntent.EXTRA_LANGUAGE, lang)
      putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
      putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
      putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, activity.packageName)
      if (segType.startsWith("silence")) {
        putExtra(RecognizerIntent.EXTRA_SEGMENTED_SESSION, RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS)
        putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 2000L)
      } else putExtra(RecognizerIntent.EXTRA_SEGMENTED_SESSION, RecognizerIntent.EXTRA_SPEECH_INPUT_MINIMUM_LENGTH_MILLIS)
      putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_MINIMUM_LENGTH_MILLIS, minMs.toLong())
    })
    Log.i(TAG, "seg start ($lang, at least $minMs ms, $segType${if (onDev) ", on-device" else ""})")
  }

  @JavascriptInterface
  fun testPlay(name: String): Boolean {
    val f = java.io.File(activity.getExternalFilesDir(null), name)
    if (!f.isFile || name.contains('/') || name.contains('\\')) return false
    main.post {
      runCatching {
        android.media.MediaPlayer().apply {
          setDataSource(f.absolutePath)
          setOnCompletionListener { it.release(); emit("test-played", JSONObject.quote(name)) }
          prepare(); start()
        }
      }.onFailure { emit("test-played", JSONObject.quote("")) }
    }
    return true
  }

  @JavascriptInterface
  fun micOpen(lang: String) {
    main.post {
      if (ContextCompat.checkSelfPermission(activity, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
        pendingMic = lang
        ActivityCompat.requestPermissions(activity, arrayOf(Manifest.permission.RECORD_AUDIO), REQUEST_MIC)
      } else startMic(lang)
    }
  }

  @JavascriptInterface
  fun micClose() {
    main.post {
      pendingMic = null
      mic?.close()
      mic = null
    }
  }

  @JavascriptInterface
  fun micGate(speaking: Boolean) {
    mic?.speaking = speaking
  }

  @JavascriptInterface
  fun micTestFile(name: String, mode: String): Boolean {
    val m = mic ?: return false
    val f = java.io.File(activity.getExternalFilesDir(null), name)
    if (!f.isFile || name.contains('/') || name.contains('\\')) return false
    m.testMode = mode
    if (Build.VERSION.SDK_INT >= 31) Log.i(TAG, "on-device recognition available: ${SpeechRecognizer.isOnDeviceRecognitionAvailable(activity)}")
    m.feedFile(f.readBytes())
    return true
  }

  private fun startMic(lang: String) {
    if (Build.VERSION.SDK_INT < 33) { micError("這支手機的 Android 版本不支援連續收音", true); return }
    if (!SpeechRecognizer.isRecognitionAvailable(activity)) { micError("這支手機沒有可用的語音辨識服務", true); return }
    mic?.close()
    mic = MicSession(lang).also { if (!it.start()) mic = null }
  }

  private inner class MicSession(private val lang: String) {
    @Volatile var speaking = false
    @Volatile private var running = false
    @Volatile private var testing = false
    @Volatile var testMode = ""
    private var onDevice: SpeechRecognizer? = null
    private var record: AudioRecord? = null
    private val effects = mutableListOf<AudioEffect>()
    private var capture: Thread? = null
    private var recognizer: SpeechRecognizer? = null
    @Volatile private var feed: Feed? = null
    private var turn = 0
    private var checked = false
    private var utterances = 0

    @SuppressLint("MissingPermission")
    fun start(): Boolean {
      val min = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
      val r = runCatching {
        AudioRecord(MediaRecorder.AudioSource.VOICE_COMMUNICATION, RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, max(min, RATE))
      }.getOrNull()
      if (r == null || r.state != AudioRecord.STATE_INITIALIZED) {
        r?.release()
        micError("麥克風打不開（可能正被別的應用程式使用）", true)
        return false
      }
      record = r
      if (AcousticEchoCanceler.isAvailable()) AcousticEchoCanceler.create(r.audioSessionId)?.let { it.enabled = true; effects.add(it) }
      if (NoiseSuppressor.isAvailable()) NoiseSuppressor.create(r.audioSessionId)?.let { it.enabled = true; effects.add(it) }
      r.startRecording()
      running = true
      Log.i(TAG, "mic open (session ${r.audioSessionId}, aec=${effects.any { it is AcousticEchoCanceler }})")
      capture = Thread({ loop(r) }, "nslm-mic").also { it.start() }
      emit("mic-ready", "true")
      return true
    }

    fun close() {
      running = false
      capture?.join(500)
      capture = null
      feed?.abort()
      feed = null
      recognizer?.cancel()
      recognizer?.destroy()
      onDevice?.destroy()
      onDevice = null
      recognizer = null
      effects.forEach { runCatching { it.release() } }
      effects.clear()
      record?.let { runCatching { it.stop() }; it.release() }
      record = null
      Log.i(TAG, "mic close ($utterances utterances)")
    }

    private fun loop(r: AudioRecord) {
      val frame = ShortArray(FRAME)
      val preroll = ArrayDeque<ByteArray>()
      var noise = 120.0
      var calib = 0
      var calibSum = 0.0
      var on = false
      var above = 0
      var below = 0
      var length = 0
      var peak = 0.0
      while (running) {
        var got = 0
        while (got < FRAME && running) { val n = r.read(frame, got, FRAME - got); if (n <= 0) break; got += n }
        if (got < FRAME) continue
        var sum = 0.0
        for (s in frame) sum += s.toDouble() * s
        val rms = sqrt(sum / FRAME)
        val bytes = ByteArray(FRAME * 2)
        for (i in 0 until FRAME) { val v = frame[i].toInt(); bytes[2 * i] = (v and 0xff).toByte(); bytes[2 * i + 1] = (v shr 8 and 0xff).toByte() }
        if (calib < CALIB) {
          calib++; calibSum += rms
          if (calib == CALIB) { noise = max(40.0, calibSum / CALIB); Log.i(TAG, "noise floor ${noise.toInt()}") }
          preroll.addLast(bytes)
          if (preroll.size > PREROLL) preroll.removeFirst()
          continue
        }
        if (testing) continue
        val rise = if (on) 0.003 else 0.01
        noise = if (rms < noise) noise * 0.9 + rms * 0.1 else noise * (1 - rise) + rms * rise
        val gate = if (speaking) 2.5 else 1.0
        val start = max(noise * 3.0, 260.0) * gate
        val stop = start * 0.55
        if (!on) {
          preroll.addLast(bytes)
          if (preroll.size > PREROLL) preroll.removeFirst()
          above = if (rms > start) above + 1 else 0
          if (above >= 6) {
            on = true; below = 0; length = 0; peak = 0.0
            emit("mic-speech", "true")
            begin(preroll.toList())
            preroll.clear()
          }
        } else {
          length++
          peak = max(peak, rms)
          val f = feed
          if (f == null || f.dead) { if (length % 50 == 0) begin(emptyList()) }
          else f.push(bytes)
          below = if (rms < stop) below + 1 else 0
          if (below >= 40 || length >= 1000) {
            on = false; above = 0
            Log.i(TAG, "speech ${length * 20} ms, noise ${noise.toInt()}, peak ${peak.toInt()}")
            emit("mic-speech", "false")
            feed?.finish()
          }
        }
      }
    }

    fun feedFile(pcm: ByteArray) {
      testing = true
      Thread({
        try {
          begin(emptyList())
          val fd = feed ?: return@Thread
          var i = 0
          while (i < pcm.size && running && !fd.dead) {
            val n = minOf(FRAME * 2, pcm.size - i)
            fd.push(pcm.copyOfRange(i, i + n)); i += n
            Thread.sleep(20)
          }
          repeat(40) { fd.push(ByteArray(FRAME * 2)); Thread.sleep(20) }
          fd.finish()
          Log.i(TAG, "test recording fed (${pcm.size / (RATE / 500)} ms)")
        } finally { testing = false }
      }, "nslm-mic-test").start()
    }

    private fun begin(head: List<ByteArray>) {
      val pipe = runCatching { ParcelFileDescriptor.createPipe() }.getOrNull() ?: return
      val f = Feed(ParcelFileDescriptor.AutoCloseOutputStream(pipe[1]))
      head.forEach { f.push(it) }
      feed?.abort()
      feed = f
      main.post { recognize(pipe[0], f) }
    }

    private fun recognize(source: ParcelFileDescriptor, f: Feed) {
      if (!running || feed !== f) { runCatching { source.close() }; f.abort(); return }
      val me = ++turn
      utterances++
      val mode = testMode
      val rec = if (mode == "ondevice" && Build.VERSION.SDK_INT >= 31 && SpeechRecognizer.isOnDeviceRecognitionAvailable(activity))
        onDevice ?: SpeechRecognizer.createOnDeviceSpeechRecognizer(activity).also { onDevice = it }
      else recognizer ?: SpeechRecognizer.createSpeechRecognizer(activity).also { recognizer = it }
      if (mode.isNotEmpty()) Log.i(TAG, "utterance ${turn}: test mode $mode (${if (rec === onDevice) "on-device recognizer" else "default recognizer"})")
      val done = { runCatching { source.close() }; f.abort(); if (feed === f) feed = null }
      rec.setRecognitionListener(object : RecognitionListener {
        override fun onReadyForSpeech(params: Bundle?) {
          if (me != turn || checked) return
          checked = true
          val am = activity.getSystemService(Context.AUDIO_SERVICE) as AudioManager
          val active = am.activeRecordingConfigurations.size
          Log.i(TAG, "recognizer ready, active recordings $active")
          if (active > 1) {
            micUnsupported = true
            Log.w(TAG, "recognizer opened its own microphone: falling back")
            main.post { if (mic === this@MicSession) { close(); mic = null }; emit("mic-fallback", "true") }
          }
        }
        override fun onBeginningOfSpeech() {}
        override fun onRmsChanged(rmsdB: Float) {}
        override fun onBufferReceived(buffer: ByteArray?) {}
        override fun onEndOfSpeech() {}
        override fun onEvent(eventType: Int, params: Bundle?) {}
        override fun onPartialResults(partialResults: Bundle?) { if (me == turn) emit("mic-partial", JSONObject.quote(best(partialResults))) }
        override fun onResults(results: Bundle?) {
          if (me != turn) return
          done()
          val text = best(results)
          Log.i(TAG, "utterance $me: result (${text.length} chars)")
          if (text.isEmpty()) emit("mic-nomatch", "true") else emit("mic-final", JSONObject.quote(text))
        }
        override fun onError(error: Int) {
          if (me != turn) return
          done()
          Log.i(TAG, "utterance $me: recognizer error $error")
          when (error) {
            SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT, SpeechRecognizer.ERROR_RECOGNIZER_BUSY, SpeechRecognizer.ERROR_CLIENT ->
              emit("mic-nomatch", "true")
            SpeechRecognizer.ERROR_NETWORK, SpeechRecognizer.ERROR_NETWORK_TIMEOUT, SpeechRecognizer.ERROR_SERVER ->
              micError("語音辨識連不上它的服務：確認網路，或在系統的語音設定下載離線語言包", false)
            else -> micError("語音辨識失敗（錯誤碼 $error）", false)
          }
        }
      })
      rec.startListening(Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
        putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
        putExtra(RecognizerIntent.EXTRA_LANGUAGE, lang)
        putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
        putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
        putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, activity.packageName)
        putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE, source)
        putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_CHANNEL_COUNT, 1)
        putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
        putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_SAMPLING_RATE, RATE)
        if (mode == "offline" || mode == "ondevice") putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
      })
      Log.i(TAG, "utterance $me: recognizer started")
    }
  }

  private class Feed(private val out: OutputStream) {
    private val queue = LinkedBlockingQueue<ByteArray>(250)
    @Volatile var dead = false
    private val writer = Thread({
      try {
        while (!dead) {
          val b = queue.poll(200, TimeUnit.MILLISECONDS) ?: continue
          if (b.isEmpty()) break
          out.write(b)
        }
      } catch (_: Exception) {
      } finally {
        dead = true
        runCatching { out.close() }
      }
    }, "nslm-mic-feed").also { it.start() }

    fun push(b: ByteArray) { if (!dead) queue.offer(b) }
    fun finish() { if (!dead) queue.offer(ByteArray(0)) }
    fun abort() { dead = true; queue.clear(); queue.offer(ByteArray(0)); runCatching { out.close() } }
  }

  private fun listen(lang: String) {
    if (!SpeechRecognizer.isRecognitionAvailable(activity)) {
      sttError("這支手機沒有可用的語音辨識服務", true)
      return
    }
    val r = recognizer ?: SpeechRecognizer.createSpeechRecognizer(activity).also {
      it.setRecognitionListener(listener)
      recognizer = it
    }
    r.startListening(Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
      putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
      putExtra(RecognizerIntent.EXTRA_LANGUAGE, lang)
      putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
      putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
      putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, activity.packageName)
    })
  }

  private fun best(results: Bundle?): String =
    results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull().orEmpty()

  private val listener = object : RecognitionListener {
    override fun onReadyForSpeech(params: Bundle?) {}
    override fun onBeginningOfSpeech() {}
    override fun onRmsChanged(rmsdB: Float) {}
    override fun onBufferReceived(buffer: ByteArray?) {}
    override fun onEndOfSpeech() {}
    override fun onEvent(eventType: Int, params: Bundle?) {}
    override fun onPartialResults(partialResults: Bundle?) = emit("stt-partial", JSONObject.quote(best(partialResults)))
    override fun onResults(results: Bundle?) = emit("stt-final", JSONObject.quote(best(results)))
    override fun onError(error: Int) {
      when (error) {
        SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT,
        SpeechRecognizer.ERROR_RECOGNIZER_BUSY, SpeechRecognizer.ERROR_CLIENT -> sttError("沒有聽到聲音", false)
        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> sttError("沒有麥克風權限：再按一次麥克風並選「允許」；系統不再詢問時，到系統設定開啟", true)
        SpeechRecognizer.ERROR_NETWORK, SpeechRecognizer.ERROR_NETWORK_TIMEOUT, SpeechRecognizer.ERROR_SERVER ->
          sttError("語音辨識連不上它的服務：確認網路，或在系統的語音設定下載離線語言包", true)
        SpeechRecognizer.ERROR_AUDIO -> sttError("麥克風錄不到聲音（可能正被別的應用程式使用）", true)
        else -> sttError("語音辨識失敗（錯誤碼 $error）", true)
      }
    }
  }

  fun shutdown() {
    tts?.shutdown()
    tts = null
    ttsReady = false
    main.post {
      recognizer?.destroy()
      recognizer = null
      mic?.close()
      mic = null
    }
  }

  companion object {
    private const val REQUEST_MIC = 4711
    private const val TAG = "NSLMMic"
    private const val RATE = 16000
    private const val FRAME = 320
    private const val PREROLL = 25
    private const val CALIB = 15
    private const val PIPE_STT_WORKS = false
  }
}
