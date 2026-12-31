package it.macrocam

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.app.AlertDialog
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.CornerPathEffect
import android.graphics.ImageFormat
import android.graphics.LinearGradient
import android.graphics.Outline
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PointF
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.SurfaceTexture
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.MeteringRectangle
import android.hardware.camera2.params.RggbChannelVector
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.ImageReader
import android.media.MediaRecorder
import android.graphics.PorterDuff
import android.graphics.PorterDuffColorFilter
import android.graphics.PorterDuffXfermode
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.provider.DocumentsContract
import android.provider.MediaStore
import android.util.Size
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.OrientationEventListener
import android.view.Surface
import android.view.TextureView
import android.view.View
import android.view.ViewGroup
import android.view.ViewOutlineProvider
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.io.File
import java.text.SimpleDateFormat
import java.util.ArrayList
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

private const val MP = ViewGroup.LayoutParams.MATCH_PARENT
private const val WC = ViewGroup.LayoutParams.WRAP_CONTENT
private val GREEN = 0xFF1FE01F.toInt()
// Cambia questo numero a ogni modifica: compare nelle impostazioni e dice subito quale versione è installata.
private const val TORCH_SETTLE_MS = 600L    // modalità torcia: attesa minima perché l'esposizione automatica si assesti con il LED acceso
private const val PRECAP_TIMEOUT_MS = 2500L // flash vero: tempo massimo di attesa della misura preliminare
private const val BUILD_TAG = "build 88 · riquadri con distanza"
private val MULS = floatArrayOf(1f, 0.7f, 0.55f)   // moltiplicatori della distanza minima di fuoco

/** Slider verticale. f = 0 in alto, 1 in basso. shutterLook = aspetto da pulsante di scatto (fuoco). */
class VSlider(c: Context, private val thumbR: Float, private val shutterLook: Boolean) : View(c) {
    var f = 0f
    var label = ""
    var labelRight = true
    var snap = 0f
    var topText = ""
    var botText = ""
    var showDot = false
    var dotOn = false
    var thumbOn = false     // manopola verde = funzione attiva (es. esposizione bloccata)
    var frozen = false      // manopola bloccata: non si sposta, resta attivo solo il tocco
    var onDot: () -> Unit = {}
    var onChange: (Float) -> Unit = {}
    var onTap: () -> Unit = {}
    var onDouble: () -> Unit = {}

    private val d = c.resources.displayMetrics.density
    private val padV get() = thumbR + 14 * d
    private val p = Paint(Paint.ANTI_ALIAS_FLAG)
    private var rel = false
    private var onThumb = false
    private var moved = false
    private var y0 = 0f
    private var f0 = 0f
    private var lastTap = 0L
    private var dotDown = false

    /** Il pallino sta subito sotto la manopola (sopra, se la manopola è in fondo). */
    private fun dotY(): Float {
        val y = ty()
        val below = y + thumbR + 16 * d
        return if (below + 11 * d <= height - 12 * d) below else y - thumbR - 16 * d
    }

    private fun hitDot(e: MotionEvent) = showDot && abs(e.x - width / 2f) <= 24 * d && abs(e.y - dotY()) <= 24 * d

    private fun ty() = padV + f * (height - 2 * padV)

    private fun setFrom(v: Float) {
        var n = v.coerceIn(0f, 1f)
        if (snap > 0f && abs(n - 0.5f) < snap) n = 0.5f
        f = n
    }

    override fun onDraw(cv: Canvas) {
        val x = width / 2f
        val y = ty()
        p.style = Paint.Style.STROKE
        p.strokeWidth = 4 * d
        p.strokeCap = Paint.Cap.ROUND
        p.color = 0x80FFFFFF.toInt()
        cv.drawLine(x, padV, x, height - padV, p)

        p.style = Paint.Style.FILL
        if (shutterLook) {
            p.color = Color.BLACK; cv.drawCircle(x, y, thumbR, p)
            p.color = Color.WHITE; cv.drawCircle(x, y, thumbR * 0.88f, p)
            p.color = Color.BLACK; cv.drawCircle(x, y, thumbR * 0.70f, p)
            p.color = Color.WHITE; cv.drawCircle(x, y, thumbR * 0.63f, p)
            if (label.isNotEmpty()) {
                p.textSize = 13 * d
                p.textAlign = Paint.Align.LEFT
                val tw = p.measureText(label)
                val m = 8 * d
                val left = if (labelRight) x + thumbR + 6 * d else x - thumbR - 6 * d - tw - 2 * m
                p.color = 0xB3000000.toInt()
                cv.drawRoundRect(left, y - 13 * d, left + tw + 2 * m, y + 13 * d, 10 * d, 10 * d, p)
                p.color = Color.WHITE
                cv.drawText(label, left + m, y + 5 * d, p)
            }
        } else {
            p.color = Color.BLACK; cv.drawCircle(x, y, thumbR, p)
            p.color = if (thumbOn) GREEN else Color.WHITE; cv.drawCircle(x, y, thumbR - 3.5f * d, p)
            p.textSize = 13 * d
            p.textAlign = Paint.Align.CENTER
            p.color = Color.BLACK
            cv.drawText(label, x, y + p.textSize / 3, p)
        }

        if (showDot) {
            val dy = dotY()
            p.style = Paint.Style.FILL
            p.color = Color.BLACK
            cv.drawCircle(x, dy, 10 * d, p)
            p.color = if (dotOn) GREEN else Color.WHITE
            cv.drawCircle(x, dy, 7.5f * d, p)
        }

        p.style = Paint.Style.FILL
        p.textSize = 10 * d
        p.textAlign = Paint.Align.CENTER
        p.color = Color.WHITE
        p.setShadowLayer(3 * d, 0f, 1f, Color.BLACK)
        cv.drawText(topText, x, 11 * d, p)
        cv.drawText(botText, x, height - 3 * d, p)
        p.clearShadowLayer()
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        val span = max(1f, height - 2 * padV)
        if (e.actionMasked == MotionEvent.ACTION_DOWN && hitDot(e)) {
            dotDown = true
            parent.requestDisallowInterceptTouchEvent(true)
            return true
        }
        if (dotDown) {
            if (e.actionMasked == MotionEvent.ACTION_UP) { dotDown = false; if (hitDot(e)) onDot() }
            else if (e.actionMasked == MotionEvent.ACTION_CANCEL) dotDown = false
            return true
        }
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                parent.requestDisallowInterceptTouchEvent(true)
                onThumb = abs(e.y - ty()) <= thumbR * 1.2f
                rel = onThumb
                y0 = e.y
                f0 = f
                moved = false
                if (!rel && !frozen) {
                    setFrom((e.y - padV) / span)
                    onChange(f)
                    invalidate()
                }
            }
            MotionEvent.ACTION_MOVE -> {
                if (frozen) {
                    // bloccato: un trascinamento non sposta nulla e non conta come tocco
                    if (abs(e.y - y0) >= 8 * d) moved = true
                    return true
                }
                if (rel) {
                    if (!moved && abs(e.y - y0) < 8 * d) return true
                    moved = true
                    setFrom(f0 + (e.y - y0) / span)
                } else {
                    setFrom((e.y - padV) / span)
                }
                onChange(f)
                invalidate()
            }
            MotionEvent.ACTION_UP -> {
                if (onThumb && !moved) {
                    onTap()
                    val n = System.currentTimeMillis()
                    if (n - lastTap < 400) onDouble()
                    lastTap = n
                }
            }
        }
        return true
    }
}

/** Barra orizzontale del bilanciamento del bianco, con calamita al centro. */
class HSlider(c: Context) : View(c) {
    var f = 0.5f
    var onChange: (Float) -> Unit = {}

    private val d = c.resources.displayMetrics.density
    private val padH get() = 14 * d
    private val p = Paint(Paint.ANTI_ALIAS_FLAG)
    private var shader: Shader? = null

    override fun onSizeChanged(w: Int, h: Int, ow: Int, oh: Int) {
        shader = LinearGradient(
            padH, 0f, w - padH, 0f,
            intArrayOf(0xFF5B8DFF.toInt(), Color.WHITE, 0xFFFFC21A.toInt()),
            floatArrayOf(0f, 0.5f, 1f), Shader.TileMode.CLAMP
        )
    }

    override fun onDraw(cv: Canvas) {
        val cy = height / 2f
        p.style = Paint.Style.FILL
        p.shader = shader
        cv.drawRoundRect(padH, cy - 4 * d, width - padH, cy + 4 * d, 4 * d, 4 * d, p)
        p.shader = null
        val x = padH + f * (width - 2 * padH)
        p.color = Color.WHITE
        cv.drawRoundRect(x - 5 * d, cy - 16 * d, x + 5 * d, cy + 16 * d, 3 * d, 3 * d, p)
        p.style = Paint.Style.STROKE
        p.strokeWidth = 1.5f * d
        p.color = Color.BLACK
        cv.drawRoundRect(x - 5 * d, cy - 16 * d, x + 5 * d, cy + 16 * d, 3 * d, 3 * d, p)
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_MOVE -> {
                parent.requestDisallowInterceptTouchEvent(true)
                var n = ((e.x - padH) / max(1f, width - 2 * padH)).coerceIn(0f, 1f)
                if (abs(n - 0.5f) < 0.05f) n = 0.5f
                f = n
                onChange(f)
                invalidate()
            }
        }
        return true
    }
}

/** Cursore del filtro bokeh: linea bianca con manopola tonda che contiene la lettera (B = sfocatura, T = tolleranza). */
class BokehSlider(c: Context, private val letter: String, private val mirrored: Boolean = false) : View(c) {
    var f = 0.5f
        set(v) { field = v.coerceIn(0f, 1f); invalidate() }
    var onChange: (Float) -> Unit = {}

    private val d = c.resources.displayMetrics.density
    private val padH get() = 26 * d
    private val p = Paint(Paint.ANTI_ALIAS_FLAG)

    override fun onDraw(cv: Canvas) {
        val cy = height / 2f
        val x = padH + (if (mirrored) 1f - f else f) * (width - 2 * padH)
        p.style = Paint.Style.STROKE
        p.strokeCap = Paint.Cap.ROUND
        p.color = 0x99000000.toInt()
        p.strokeWidth = 5 * d
        cv.drawLine(4 * d, cy, width - 4 * d, cy, p)
        p.color = Color.WHITE
        p.strokeWidth = 2.5f * d
        cv.drawLine(4 * d, cy, width - 4 * d, cy, p)
        p.style = Paint.Style.FILL
        p.color = Color.WHITE
        cv.drawCircle(x, cy, 19 * d, p)
        p.style = Paint.Style.STROKE
        p.strokeWidth = 3 * d
        p.color = Color.BLACK
        cv.drawCircle(x, cy, 19 * d, p)
        p.style = Paint.Style.FILL
        p.textAlign = Paint.Align.CENTER
        p.typeface = Typeface.DEFAULT_BOLD
        p.textSize = (if (letter.length > 1) 15 else 20) * d
        cv.drawText(letter, x, cy - (p.ascent() + p.descent()) / 2f, p)
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_MOVE -> {
                parent.requestDisallowInterceptTouchEvent(true)
                val u = ((e.x - padH) / max(1f, width - 2 * padH)).coerceIn(0f, 1f)
                f = if (mirrored) 1f - u else u
                onChange(f)
            }
        }
        return true
    }
}

/** TextureView che mantiene le proporzioni dell'anteprima. */
class AutoTex(c: Context) : TextureView(c) {
    var cover = false   // true: riempie tutta l'area tagliando ciò che sporge; false: immagine intera con bande
    private var rw = 0
    private var rh = 0
    fun setAspect(w: Int, h: Int) {
        rw = w
        rh = h
        requestLayout()
    }

    override fun onMeasure(ws: Int, hs: Int) {
        val w = MeasureSpec.getSize(ws)
        val h = MeasureSpec.getSize(hs)
        if (rw == 0 || rh == 0) {
            setMeasuredDimension(w, h)
            return
        }
        if (cover) {
            if (w.toLong() * rh < h.toLong() * rw) setMeasuredDimension((h.toLong() * rw / rh).toInt(), h)
            else setMeasuredDimension(w, (w.toLong() * rh / rw).toInt())
        } else if (w.toLong() * rh < h.toLong() * rw) setMeasuredDimension(w, w * rh / rw)
        else setMeasuredDimension(h * rw / rh, h)
    }
}

/** Ingranaggio delle impostazioni, disegnato (il glifo di testo cambia forma e dimensione da telefono a telefono). */
class GearView(c: Context) : View(c) {
    private val ring = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFFB4B4B8.toInt(); style = Paint.Style.STROKE }
    private val tooth = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFFB4B4B8.toInt() }
    private val r = RectF()
    override fun onDraw(cv: Canvas) {
        val cx = width / 2f
        val cy = height / 2f
        val big = min(width, height) / 2f - 3f * resources.displayMetrics.density
        ring.strokeWidth = big * 0.34f
        cv.drawCircle(cx, cy, big * 0.58f, ring)
        for (i in 0 until 8) {
            cv.save()
            cv.rotate(i * 45f, cx, cy)
            r.set(cx - big * 0.15f, cy - big, cx + big * 0.15f, cy - big * 0.68f)
            cv.drawRoundRect(r, big * 0.05f, big * 0.05f, tooth)
            cv.restore()
        }
    }
}

class Shutter(c: Context) : View(c) {
    private var down = false
    private val p = Paint(Paint.ANTI_ALIAS_FLAG)
    private val bmpP = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    /** Se presente, il pulsante mostra questa immagine (modalità bokeh) invece del cerchio bianco. */
    var skin: Bitmap? = null
        set(v) { field = v; invalidate() }

    override fun onDraw(cv: Canvas) {
        val sk = skin
        if (sk != null) {
            val k = if (down) 0.92f else 1f
            val w = width * k
            val l = (width - w) / 2f
            cv.drawBitmap(sk, null, RectF(l, l, l + w, l + w), bmpP)
            return
        }
        val r = width / 2f
        p.color = Color.WHITE
        p.style = Paint.Style.STROKE
        p.strokeWidth = r * 0.11f
        cv.drawCircle(r, r, r - p.strokeWidth / 2, p)
        p.style = Paint.Style.FILL
        cv.drawCircle(r, r, (r - r * 0.2f) * (if (down) 0.88f else 1f), p)
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> { down = true; invalidate() }
            MotionEvent.ACTION_UP -> { down = false; invalidate(); performClick() }
            MotionEvent.ACTION_CANCEL -> { down = false; invalidate() }
        }
        return true
    }

    override fun performClick(): Boolean = super.performClick()
}

/** Triangolino bianco (nessuno stato attivo). */
class Tri(c: Context, private val left: Boolean) : View(c) {
    private val p = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        pathEffect = CornerPathEffect(5f * c.resources.displayMetrics.density)
    }

    override fun onDraw(cv: Canvas) {
        val w = width.toFloat()
        val h = height.toFloat()
        val path = Path()
        if (left) {
            path.moveTo(w * 0.78f, h * 0.18f); path.lineTo(w * 0.20f, h * 0.5f); path.lineTo(w * 0.78f, h * 0.82f)
        } else {
            path.moveTo(w * 0.22f, h * 0.18f); path.lineTo(w * 0.80f, h * 0.5f); path.lineTo(w * 0.22f, h * 0.82f)
        }
        path.close()
        cv.drawPath(path, p)
    }
}

/** Vista con le stesse proporzioni dell'anteprima. */
open class AspectView(c: Context) : View(c) {
    var cover = false   // true: riempie tutta l'area tagliando ciò che sporge; false: immagine intera con bande
    private var rw = 0
    private var rh = 0
    fun setAspect(w: Int, h: Int) {
        rw = w
        rh = h
        requestLayout()
    }

    override fun onMeasure(ws: Int, hs: Int) {
        val w = MeasureSpec.getSize(ws)
        val h = MeasureSpec.getSize(hs)
        if (rw == 0 || rh == 0) {
            setMeasuredDimension(w, h)
            return
        }
        if (cover) {
            if (w.toLong() * rh < h.toLong() * rw) setMeasuredDimension((h.toLong() * rw / rh).toInt(), h)
            else setMeasuredDimension(w, (w.toLong() * rh / rw).toInt())
        } else if (w.toLong() * rh < h.toLong() * rw) setMeasuredDimension(w, w * rh / rw)
        else setMeasuredDimension(h * rw / rh, h)
    }
}

/** Finestra mobile: mostra il riquadro che verrà ingrandito (si trascina); con lo zoom attivo sparisce. */
class Reticle(c: Context) : AspectView(c) {
    var win = 0f
    var px = 0.5f
    var py = 0.5f
    private val d = c.resources.displayMetrics.density
    private val p = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND }

    override fun onDraw(cv: Canvas) {
        if (win <= 0f || win >= 0.98f) return
        val w = width.toFloat()
        val h = height.toFloat()
        val cx = px * w
        val cy = py * h
        for (pass in 0..1) {
            p.strokeWidth = if (pass == 0) 3.5f * d else 1.5f * d
            p.color = if (pass == 0) 0x99000000.toInt() else 0xCCFFFFFF.toInt()
            cv.drawRect(cx - w * win / 2, cy - h * win / 2, cx + w * win / 2, cy + h * win / 2, p)
        }
    }
}

/** Contenitore dell'anteprima: se il tocco inizia sulla finestra mobile, la finestra vince sui selettori. */
class Stage(c: Context) : FrameLayout(c) {
    var grab: (MotionEvent) -> Boolean = { false }

    override fun onInterceptTouchEvent(e: MotionEvent): Boolean {
        if (e.actionMasked == MotionEvent.ACTION_DOWN && grab(e)) return true
        return super.onInterceptTouchEvent(e)
    }
}

class MainActivity : Activity() {

    // ---- UI ----
    private lateinit var prefs: SharedPreferences
    private lateinit var stage: FrameLayout
    private lateinit var tv: AutoTex
    private lateinit var reticle: Reticle
    private lateinit var sl: VSlider
    private lateinit var ex: VSlider
    private lateinit var wb: HSlider
    private lateinit var msgV: TextView
    private lateinit var flashV: View
    private lateinit var promptV: LinearLayout
    private lateinit var thumbV: ImageView
    private lateinit var tvTime: TextView
    private lateinit var tvIsoVal: TextView   // layout compatto: «ISO: valore»
    private lateinit var tvWbc: TextView      // layout compatto: «WB» (verde = bloccato)
    @Volatile private var compact = false
    private var coverFit = false      // impostazione: anteprima adattata alla finestra (taglia) o intera con bande grigie
    private val compactSp = ArrayList<View>()   // distanziatori che distribuiscono i comandi nella barra compatta
    @Volatile private var isoSeen = false
    @Volatile private var expSeen = false
    private lateinit var tvMacro: TextView
    private lateinit var tvLock: TextView
    private lateinit var lampBtn: ImageView
    private lateinit var flashBtn: ImageView
    private val isoBtns = ArrayList<TextView>()
    private val topChips = ArrayList<TextView>()
    private lateinit var hdrV: LinearLayout
    private lateinit var wrowV: LinearLayout
    private lateinit var barV: LinearLayout
    private val ui = Handler(Looper.getMainLooper())
    private var settingsBox: LinearLayout? = null
    private var dlg: AlertDialog? = null

    // ---- camera ----
    private var bgT: HandlerThread? = null
    private var bg: Handler? = null
    private var cam: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private var pSurface: Surface? = null
    @Volatile private var opening = false
    @Volatile private var creating = false
    private var camId = ""
    private var sensorOri = 90
    private var arr = Rect()
    private var jpeg = Size(0, 0)
    private var prev = Size(0, 0)
    private var minFocus = 0f
    private var manualFocus = false
    private var afMacroOk = false      // il telefono dichiara CONTROL_AF_MODE_MACRO
    private var afAutoOk = false       // il telefono dichiara CONTROL_AF_MODE_AUTO
    private val afModeOk: Boolean get() = afMacroOk || afAutoOk
    /** Autofocus normale a scatto singolo; la modalità macro dei driver LEGACY perde il fuoco allo scatto. */
    private val afModeVal: Int get() =
        if (afAutoOk) CameraMetadata.CONTROL_AF_MODE_AUTO else CameraMetadata.CONTROL_AF_MODE_MACRO
    private var maxAfRegions = 0
    @Volatile private var afState = -1
    @Volatile private var aeState = -1
    /** Telefoni senza fuoco manuale (es. fotocamere LEGACY): si usa l'autofocus in modalità macro. */
    private val afAssist: Boolean get() = macroOn && !manualFocus && afModeOk
    private var manualOk = false
    private var wbOk = false
    private var awbLockOk = false
    private var aeAlwaysFlashOk = false
    private var isoMin = 0
    private var isoMax = 0
    private var expMin = 0L
    private var expMax = 0L
    private var aeStep = 0f
    private var aeMin = 0f
    private var aeMax = 0f
    private var aeIdxMin = 0
    private var aeIdxMax = 0
    private var diag = ""
    @Volatile private var lastFlashState = -1
    @Volatile private var lastFlashStrategy = "nessuna"

    // ---- stato ----
    private var macroOn = true
    private var focusD = 0f
    private var isoVal = 0
    private var t0 = 10_000_000.0
    private var exEv = 0f
    private var zoomed = false
    private var big = false           // pallino: zoom 10× invece di 5×
    @Volatile private var maxZoom = 1f
    private var minMul = 0.55f           // moltiplicatore della distanza minima (impostazioni)
    @Volatile private var gotFocusD = 0f
    /** Ingrandimento in uso: 5× o 10×, ma mai oltre il massimo che il telefono permette. */
    private val zoomF: Float get() = min(if (big) 10f else 5f, max(1f, maxZoom))
    /** Estremo vicino della scala, in diottrie (più alto = più vicino). */
    private val effMin: Float get() = if (minFocus > 1f) minFocus / minMul else minFocus
    private val P = PointF(0.5f, 0.5f)
    private var wbShift = 0f
    private var wbLockBtn = false
    private var exLock = false        // esposizione bloccata (manopola verde)
    private var aeLockOk = false
    private var flashOk = false       // il telefono ha il LED
    @Volatile private var lampOn = false        // lampada: LED acceso fisso per illuminare la scena (si spegne uscendo dall'app)
    private var flashOn = false       // flash: il LED lampeggia solo al momento dello scatto
    @Volatile private var flashSeq = false     // scatto con flash in corso
    @Volatile private var flashAdj = 0f        // correzione di luminosità dello scatto con flash, in EV: negativa = più scura, positiva = più chiara (0 = come decide il telefono)
    private var flashMode = 0                  // 0 = flash vero (impulso del LED), 1 = torcia (luce continua durante lo scatto)
    @Volatile private var flashTorchSeq = false   // lo scatto con flash in corso usa la torcia invece dell'impulso
    @Volatile private var precapPhase = 0      // misura preliminare: 0 inattiva, 1 attendo che parta, 2 attendo che finisca
    @Volatile private var precapToken = 0
    @Volatile private var precapT0 = 0L
    @Volatile private var precapSeenMs = 0L
    @Volatile private var precapInfo = "—"

    private lateinit var promptTxt: TextView

    @Volatile private var baseG: RggbChannelVector? = null
    @Volatile private var baseT: ColorSpaceTransform? = null
    @Volatile private var usedManual = false
    @Volatile private var lastExp = 10_000_000L
    @Volatile private var lastIso = 100
    @Volatile private var lensMoving = false
    @Volatile private var pend = false
    @Volatile private var busy = false
    private var devOri = 0
    private var lastJpegOri = 0
    private var lastUri: Uri? = null
    private var lblT = 0L

    // ---- filtro bokeh ----
    private var bokehOn = false
    private var bkEngineOk = false
    /** 0 spento · 1 primo scatto · 2 secondo scatto (fuoco minimo) · 3 elaborazione · 4 regolazione T/B · 5 salvataggio */
    @Volatile private var bkStage = 0                 // 6 = raccolta dei riquadri dopo i due scatti
    private val bkAncore = ArrayList<Float>()         // [u, v, diottrie, mezzo lato] per riquadro; il primo è il soggetto
    private var bkInviaBtn: TextView? = null
    private lateinit var bkBottomRow: LinearLayout     // riga in basso: messaggio di stato e pulsante Invia
    @Volatile private var bkGen = 0              // cambia a ogni uscita: scarta i risultati arrivati in ritardo
    @Volatile private var bkForceD = 0f          // se > 0, la lente va a questa distanza (diottrie) invece che sul cursore
    @Volatile private var bkHaveRes = false
    @Volatile private var bkExpNs = 0L
    @Volatile private var bkIsoV = 0
    @Volatile private var bkGains: RggbChannelVector? = null
    @Volatile private var bkTrans: ColorSpaceTransform? = null
    @Volatile private var bkFocusBytes: ByteArray? = null
    @Volatile private var bkBgBytes: ByteArray? = null
    private var bkFocusOri = 0
    private var bkJob: BokehJob? = null
    private var bkTau = 2.0
    // parametri per livello, indice 0..6 = livello −2…4
    private val bkLvB = doubleArrayOf(0.58, 0.44, 0.0, 0.44, 0.58, 0.70, 0.81)   // B: quanto è sfocato il livello (0..1); il livello 0 è sempre 0
    private val bkLvM = DoubleArray(7)                                         // M: morbidezza del bordo del livello verso quello dietro (0..1)
    private var bkGreyF = 0.5f; private var bkPSizeF = 0.3f; private var bkSoftF = 0.5f      // pennello grigio (0..1)
    private fun bkPaintDp() = 3f + 60f * bkPSizeF
    private lateinit var bkPaintBtn: TextView
    private lateinit var bkCopiaBtn: TextView                 // contagocce della sfocatura = strumento 8
    private var bkCopiaDa: FloatArray? = null                 // punto di origine (u, v) scelto col primo tocco
    private val bkLazo = ArrayList<Float>()                   // Copia: contorno che si sta tracciando (coordinate maschera)
    private val bkLazoPath = android.graphics.Path()          // la sua traccia sullo schermo
    private val bkLazoDisegno = object : android.graphics.drawable.Drawable() {
        private val p = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; color = Color.YELLOW }
        override fun draw(c: Canvas) { p.strokeWidth = dpf(1.5f); c.drawPath(bkLazoPath, p) }
        override fun setAlpha(alpha: Int) {}
        override fun setColorFilter(cf: android.graphics.ColorFilter?) {}
        @Suppress("OVERRIDE_DEPRECATION")
        override fun getOpacity() = android.graphics.PixelFormat.TRANSLUCENT
    }
    private lateinit var bkAloneBtn: TextView                 // toglie lo sconfinamento attorno ai fili = strumento 9
    private lateinit var bkFiliBtn: TextView                  // pennello Fili = strumento 7
    private lateinit var bkLevelsBox: LinearLayout
    private lateinit var bkSliderLB: BokehSlider
    private lateinit var bkSliderB: BokehSlider        // sfocatura dello sfondo, sempre a portata nel ritocco
    private lateinit var bkSliderLM: BokehSlider
    private var bkLevelsOpen = false                  // finestra Paint aperta
    private var bkEraserMode = 0                      // 0 = nessuno strumento, 1 = meno (cancella), 2 = più (aggiunge una luce), 3 = livello di sfocatura
    private var bkBrushSize = 1                       // 0 = S, 1 = M, 2 = L
    private var bkZoom = 1f                           // ingrandimento dell'anteprima (1 = immagine intera)
    private var bkTx = 0f; private var bkTy = 0f      // posizione dell'immagine sullo schermo
    private var bkMulti = false                       // nel gesto in corso è comparso un secondo dito
    private var bkDownT = 0L; private var bkLastTapT = 0L; private var bkLastTapX = 0f; private var bkLastTapY = 0f
    private var bkLightMode = false                      // modalità LUCI: si vedono e si ritoccano le luci degli anelli
    private var bkLights: FloatArray? = null              // luci attive: cx, cy, r (foto a fuoco)
    private lateinit var bkLightBtn: TextView
    private var bkRingToastN = -2                        // ultimo numero di luci annunciato
    private var bkOrigView = false                        // tasto ORIG premuto: si vede la sola foto a fuoco
    private var bkPrevBmp: Bitmap? = null                 // ultima anteprima (1/2) ricevuta
    private lateinit var bkSpin: android.widget.ProgressBar
    private val bkSpinShow = Runnable { if (::bkSpin.isInitialized) bkSpin.visibility = View.VISIBLE }
    private var bkMoved = false                       // il dito si è mosso abbastanza da disegnare
    private var bkDownX = 0f; private var bkDownY = 0f; private var bkLastX = 0f; private var bkLastY = 0f
    private lateinit var bkScaleDet: ScaleGestureDetector
    private var bkPhotoF = 0.45f                      // trasparenza della foto guida disegnata sopra le maschere
    private lateinit var bkSliderO: BokehSlider; private lateinit var bkSliderOP: BokehSlider   // cursore O: in basso e nella finestra Paint
    private var bkOpen = 0                            // anteprima aperta: 0 = no, 1 = scala fissa, 2 = spalmata
    private var bkMode = 0                            // ultima scelta: è quella che viene salvata (0 = mai scelta)
    private val bkLiveExec = java.util.concurrent.Executors.newSingleThreadExecutor()
    private var bkPending: org.json.JSONObject? = null                 // impostazioni di un progetto in apertura
    private var bkSavedSig: Int? = null              // stato dei ritocchi all'ultimo salvataggio (null = mai salvato)
    private var bkRings = false                       // anelli dei punti luce (visibili in anteprima e nel salvataggio)
    private lateinit var bkRingBtn: TextView
    private val bkModeBtns = ArrayList<TextView>()
    private val bkRedo = ArrayList<FloatArray>()
    private var bkLive: Array<Bitmap?>? = null        // foto, livello inferiore, livello superiore (per disegnare dal vivo)
    private var bkShown: Bitmap? = null               // quello che si vede mentre si ritocca
    private val bkRot = Matrix()
    private var bkLast: FloatArray? = null
    private var bkStale = false
    private var bkFocusUri: Uri? = null               // foto a fuoco già messa in salvo uscendo dall'app
    private lateinit var bkPeekBtn: LinearLayout
    private val bkStrokes = ArrayList<FloatArray>()   // tratti conclusi: [raggio, u0, v0, u1, v1, ...]
    private var bkCur: ArrayList<Float>? = null       // tratto in corso
    private var bkPrevBusy = false
    private var bkPrevAgain = false
    private val bkExec: ExecutorService = Executors.newSingleThreadExecutor()
    private var bkDlg: AlertDialog? = null
    private lateinit var bokehBtn: ImageView
    private lateinit var shutterV: Shutter
    private lateinit var bkView: ImageView
    private lateinit var bkMsgV: TextView
    private lateinit var bkBox: LinearLayout
    private lateinit var bkTopBox: LinearLayout      // il menu in alto della fotocamera (hdr + wrow)
    private lateinit var bkEdBar: LinearLayout       // barra strumenti dell'editor, nello stesso spazio
    private lateinit var bkMinusBtn: TextView
    private lateinit var bkPlusBtn: TextView
    private lateinit var bkSizeBtn: TextView
    private lateinit var bkTopArea: FrameLayout
    private lateinit var bkSliderR: BokehSlider
    private var bkRingTol = 0.3f                      // tolleranza di rilevamento delle luci (0 = severa, 1 = larga)
    private val bkClic by lazy { BitmapFactory.decodeResource(resources, R.drawable.bokeh_clic) }
    private val bkSaveBmp by lazy { BitmapFactory.decodeResource(resources, R.drawable.bokeh_save) }

    // ---- voce ----
    private var vmode = 0   // 0 spento, 2 rumore vocale
    private val noiseOn: Boolean get() = vmode == 2
    private var nSens = 1
    @Volatile private var noiseRun = false
    private var noiseThread: Thread? = null
    private var rec: AudioRecord? = null
    @Volatile private var nLevel = 0f
    @Volatile private var nThr = 0f
    @Volatile private var nBase = 0f
    @Volatile private var nHits = 0

    @Volatile private var vShot = "nessuno"
    private var busySince = 0L
    private var voiceDiagTv: TextView? = null
    private val diagTick = object : Runnable {
        override fun run() {
            refreshVoiceDiag()
            if (dlg?.isShowing == true) ui.postDelayed(this, 300)
        }
    }

    private val oriL by lazy {
        object : OrientationEventListener(this) {
            override fun onOrientationChanged(o: Int) {
                if (o != ORIENTATION_UNKNOWN) devOri = ((o + 45) / 90 * 90) % 360
            }
        }
    }

    private val zoomOffR = Runnable { zoomed = false; updateReticle(); update() }
    private val hideMsg = Runnable { msgV.visibility = View.GONE }
    private val hidePrompt = Runnable { promptV.visibility = View.GONE }
    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).roundToInt()
    private fun dpf(v: Float): Float = v * resources.displayMetrics.density
    private fun dpf(v: Int): Float = v * resources.displayMetrics.density

    // =====================================================================
    // Ciclo di vita
    // =====================================================================
    private var showingCrash = false

    override fun onCreate(b: Bundle?) {
        super.onCreate(b)
        val crashF = File(filesDir, "crash.txt")
        if (crashF.exists()) {
            val txt = try { crashF.readText() } catch (t: Throwable) { "(illeggibile)" }
            crashF.delete()
            showingCrash = true
            val t = TextView(this)
            t.text = "ERRORE DELL'ULTIMO AVVIO (fai uno screenshot e mandalo):\n\n" + txt.take(3500)
            t.textSize = 11f
            t.setTextColor(Color.WHITE)
            t.setPadding(24, 48, 24, 24)
            val sv = ScrollView(this)
            sv.setBackgroundColor(Color.BLACK)
            sv.addView(t)
            setContentView(sv)
            return
        }
        Thread.setDefaultUncaughtExceptionHandler { _, e ->
            try { crashF.writeText(android.util.Log.getStackTraceString(e)) } catch (t: Throwable) {}
            android.os.Process.killProcess(android.os.Process.myPid())
            System.exit(10)
        }
        prefs = getSharedPreferences("macro", MODE_PRIVATE)
        if (!prefs.getBoolean("defaults23", false)) {
            prefs.edit()
                .putInt("minf", 2)
                .putInt("fit", 1)
                .putInt("vmode", 0)
                .putBoolean("defaults23", true)
                .apply()
        }
        minMul = MULS[prefs.getInt("minf", 2).coerceIn(0, MULS.size - 1)]
        vmode = prefs.getInt("vmode", 0)
        coverFit = prefs.getInt("fit", 1) == 1
        flashOn = prefs.getBoolean("flash", false)
        flashAdj = prefs.getInt("flashadj", 0).toFloat()
        flashMode = prefs.getInt("flashmode", 0)
        nSens = prefs.getInt("nsens", 1)
        bokehOn = prefs.getBoolean("bokeh", false)
        bkEngineOk = BokehEngine.init()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        window.statusBarColor = Color.BLACK
        window.navigationBarColor = Color.BLACK
        buildUi()
        askPerms()
    }

    override fun onResume() {
        super.onResume()
        if (showingCrash) return
        bgT = HandlerThread("cam").also { it.start() }
        bg = Handler(bgT!!.looper)
        oriL.enable()
        if (tv.isAvailable) openCamera()
        startMic()
    }

    override fun onPause() {
        if (showingCrash) { super.onPause(); return }
        stopMic()
        bkOnPause()
        oriL.disable()
        ui.removeCallbacks(zoomOffR)
        if (exLock) { exLock = false; applyExLock() }
        lampOn = false
        flashSeq = false
        flashTorchSeq = false
        precapPhase = 0
        applyLampFlash()
        closeCamera()
        bgT?.quitSafely()
        bgT = null
        bg = null
        super.onPause()
    }

    private fun has(p: String): Boolean =
        Build.VERSION.SDK_INT < 23 || checkSelfPermission(p) == PackageManager.PERMISSION_GRANTED

    private fun askRuntime(p: Array<String>, code: Int) {
        if (Build.VERSION.SDK_INT >= 23) requestPermissions(p, code)
    }

    private fun askPerms() {
        val need = ArrayList<String>()
        if (!has(Manifest.permission.CAMERA))
            need.add(Manifest.permission.CAMERA)
        if (Build.VERSION.SDK_INT < 29 &&
            !has(Manifest.permission.WRITE_EXTERNAL_STORAGE)
        ) need.add(Manifest.permission.WRITE_EXTERNAL_STORAGE)
        if (need.isNotEmpty()) askRuntime(need.toTypedArray(), 1)
    }

    override fun onRequestPermissionsResult(rc: Int, p: Array<out String>, r: IntArray) {
        super.onRequestPermissionsResult(rc, p, r)
        if (rc == 2) {
            if (r.isNotEmpty() && r[0] == PackageManager.PERMISSION_GRANTED) startMic()
            else { setVmode(0); toast("Serve il permesso del microfono") }
            return
        }
        if (has(Manifest.permission.CAMERA)) {
            if (tv.isAvailable) openCamera()
        } else toast("Serve il permesso della fotocamera")
    }

    // =====================================================================
    // Interfaccia
    // =====================================================================
    private fun chip(t: String) = TextView(this).apply {
        text = t
        textSize = 12f
        typeface = Typeface.DEFAULT_BOLD
        setTextColor(Color.WHITE)
        gravity = Gravity.CENTER
        maxLines = 1
        setPadding(dp(4), dp(8), dp(4), dp(8))
    }

    private fun buildUi() {
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setBackgroundColor(Color.BLACK) }
        // il menu in alto sta in un contenitore: in modalità editor viene nascosto (INVISIBLE, così il layout non cambia)
        // e nello stesso spazio compare la barra strumenti
        val topBox = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val topArea = FrameLayout(this)
        topArea.addView(topBox, FrameLayout.LayoutParams(MP, WC))
        root.addView(topArea, LinearLayout.LayoutParams(MP, WC))
        bkTopBox = topBox
        bkTopArea = topArea

        val hdr = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(6), dp(2), dp(8), 0)
        }
        hdrV = hdr
        val gear = GearView(this).apply { setOnClickListener { showSettings() } }
        hdr.addView(gear, LinearLayout.LayoutParams(dp(34), dp(40)))
        val isoLbl = chip("ISO:").apply { setPadding(dp(2), dp(8), dp(4), dp(8)) }
        topChips.add(isoLbl)
        val projP = chip("P").apply {
            setPadding(dp(8), dp(6), dp(8), dp(6))
            background = GradientDrawable().apply { cornerRadius = dpf(8); setColor(0x44FFFFFF) }
            setOnClickListener { bkProjectOpenWindow() }                 // apre un progetto salvato, senza scattare una foto bokeh
        }
        topChips.add(projP)
        hdr.addView(projP, LinearLayout.LayoutParams(WC, WC).apply { marginStart = dp(6) })
        hdr.addView(isoLbl, LinearLayout.LayoutParams(WC, WC).apply { marginStart = dp(8) })
        for (i in intArrayOf(50, 100, 200, 400, 0)) {
            val t = chip(if (i == 0) "AUTO" else "$i").apply { tag = i; setOnClickListener { setIso(i) } }
            isoBtns.add(t)
            topChips.add(t)
            hdr.addView(t)
        }
        tvIsoVal = chip("ISO: —").apply { visibility = View.GONE }
        topChips.add(tvIsoVal)
        hdr.addView(tvIsoVal, LinearLayout.LayoutParams(WC, WC).apply { marginStart = dp(10) })
        fun spacer(): View = View(this).apply { visibility = View.GONE; compactSp.add(this) }
        hdr.addView(spacer(), LinearLayout.LayoutParams(0, 1, 1f))
        tvWbc = chip("BLOCCO WB").apply {
            visibility = View.GONE
            setOnClickListener { wbLockBtn = !wbLockBtn; updateWbUi(); update() }
        }
        topChips.add(tvWbc)
        hdr.addView(tvWbc, LinearLayout.LayoutParams(WC, WC).apply { marginStart = dp(4) })
        hdr.addView(spacer(), LinearLayout.LayoutParams(0, 1, 1f))
        tvMacro = chip("MACRO").apply { setOnClickListener { setMacro(!macroOn) } }
        topChips.add(tvMacro)
        hdr.addView(tvMacro, LinearLayout.LayoutParams(WC, WC).apply { marginStart = dp(8) })
        hdr.addView(spacer(), LinearLayout.LayoutParams(0, 1, 1f))
        tvTime = chip("1:—").apply { gravity = Gravity.END }
        topChips.add(tvTime)
        hdr.addView(tvTime, LinearLayout.LayoutParams(0, WC, 1f))
        topBox.addView(hdr, LinearLayout.LayoutParams(MP, WC))

        val wrow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(6), 0, dp(8), dp(2))
        }
        wb = HSlider(this)
        wb.onChange = { f -> onWb(f) }
        wrow.addView(wb, LinearLayout.LayoutParams(0, dp(40), 1f))
        tvLock = chip("BLOCCATO").apply { setOnClickListener { toggleWbLock() } }
        topChips.add(tvLock)
        wrow.addView(tvLock, LinearLayout.LayoutParams(WC, WC).apply { marginStart = dp(8) })
        fun icon(desc: String, click: () -> Unit) = ImageView(this).apply {
            scaleType = ImageView.ScaleType.FIT_CENTER
            setPadding(dp(6), dp(6), dp(6), dp(6))
            contentDescription = desc
            visibility = View.GONE
            setOnClickListener { click() }
        }
        lampBtn = icon("Lampada") { toggleLamp() }
        flashBtn = icon("Flash") { toggleFlash() }
        wrow.addView(lampBtn, LinearLayout.LayoutParams(dp(42), dp(42)).apply { marginStart = dp(6) })
        wrow.addView(flashBtn, LinearLayout.LayoutParams(dp(42), dp(42)).apply { marginStart = dp(2) })
        wrowV = wrow
        topBox.addView(wrow, LinearLayout.LayoutParams(MP, WC))

        stage = Stage(this).apply { clipChildren = false; setBackgroundColor(Color.BLACK); grab = { e -> windowHit(e) } }
        tv = AutoTex(this)
        tv.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(s: SurfaceTexture, w: Int, h: Int) {
                if (cam != null) createSession() else openCamera()
            }
            override fun onSurfaceTextureSizeChanged(s: SurfaceTexture, w: Int, h: Int) {
                if (cam != null && session == null) createSession()
            }
            override fun onSurfaceTextureDestroyed(s: SurfaceTexture): Boolean = true
            override fun onSurfaceTextureUpdated(s: SurfaceTexture) {}
        }
        stage.addView(tv, FrameLayout.LayoutParams(MP, MP, Gravity.CENTER))
        tv.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> ui.post { fitSliders() } }

        var downZoomed = false
        var dx0 = 0f
        var dy0 = 0f
        var lastStageTap = 0L
        stage.setOnTouchListener { _, e ->
            if (bkStage != 0 && bkStage != 6) return@setOnTouchListener true
            when (e.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    downZoomed = zoomed
                    dx0 = e.x
                    dy0 = e.y
                    if (!zoomed) { grabOffset(e); movePoint(e) }
                }
                MotionEvent.ACTION_MOVE -> if (!zoomed && !downZoomed) movePoint(e)
                MotionEvent.ACTION_UP -> {
                    if (downZoomed && zoomed && abs(e.x - dx0) < dpf(24) && abs(e.y - dy0) < dpf(24)) {
                        if (afAssist) {
                            val n = System.currentTimeMillis()
                            if (n - lastStageTap < 450) { lastStageTap = 0L; zoomOffR.run() }
                            else { lastStageTap = n; triggerAf() }
                        } else zoomOffR.run()
                    } else if (!downZoomed && afAssist) triggerAf()
                    downZoomed = false
                }
            }
            true
        }

        sl = VSlider(this, dpf(30), true)
        ex = VSlider(this, dpf(25), false)
        ex.f = 0.5f
        ex.snap = 0.045f
        sl.onChange = { f -> onFocus(f) }
        sl.onTap = { if (bkStage == 0 || bkStage == 6) onShutter() }        // durante il ritocco un tocco sul cursore non salva
        sl.onDot = { toggleBig() }
        ex.onChange = { f -> onExp(f) }
        ex.onTap = { toggleExLock() }
        ex.onDouble = { if (!exLock) { ex.f = 0.5f; onExp(0.5f); ex.invalidate() } }
        stage.addView(sl)
        stage.addView(ex)
        reticle = Reticle(this)
        stage.addView(reticle, FrameLayout.LayoutParams(MP, MP, Gravity.CENTER))

        // ---- filtro bokeh: copertura dell'anteprima, messaggio di stato, cursori B e T ----
        bkView = ImageView(this).apply {
            scaleType = ImageView.ScaleType.MATRIX                // posizione e ingrandimento li gestiamo noi (bkApplyMatrix)
            setBackgroundColor(Color.BLACK)
            visibility = View.GONE
            isClickable = true
            setOnTouchListener { _, e -> bkTouch(e) }
        }
        stage.addView(bkView, FrameLayout.LayoutParams(MP, MP))
        bkAimView = AimView(this)
        stage.addView(bkAimView, FrameLayout.LayoutParams(MP, MP))
        bkView.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> bkApplyMatrix() }
        bkScaleDet = ScaleGestureDetector(this, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(d: ScaleGestureDetector): Boolean { if (bkStage == 4) bkZoomBy(d.scaleFactor, d.focusX, d.focusY); return true }
        }).apply { isQuickScaleEnabled = false }
        bkMsgV = TextView(this).apply {
            setTextColor(Color.WHITE); textSize = 12f; visibility = View.GONE
            gravity = Gravity.CENTER; maxLines = 1
            setPadding(dp(12), 0, dp(12), 0)
            background = GradientDrawable().apply { cornerRadius = dpf(17); setColor(0xE61C1C1E.toInt()) }
        }
        bkBottomRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
        bkBottomRow.addView(bkMsgV, LinearLayout.LayoutParams(WC, dp(34)).apply { marginStart = dp(4); marginEnd = dp(4) })
        stage.addView(bkBottomRow, FrameLayout.LayoutParams(WC, WC, Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL).apply { bottomMargin = dp(10) })
        bkBox = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; visibility = View.GONE }
        bkSliderR = BokehSlider(this, "R").apply { f = 0.3f; onChange = { v -> bkRingTol = v; bkRefreshSoon() }; visibility = View.GONE }
        fun guida() = BokehSlider(this, "O").apply { f = bkPhotoF; onChange = { v -> bkPhotoF = v; bkCompose(null); bkView.invalidate() } }
        bkSliderO = guida(); bkSliderOP = guida()
        // maniglia: trascinandola il pannello dei cursori si sposta in su o in giù; la posizione si ricorda
        val tiraCursori = TextView(this).apply {
            text = "↕"; textSize = 18f; setTextColor(Color.WHITE); gravity = Gravity.CENTER
            background = GradientDrawable().apply { cornerRadius = dpf(12); setColor(0xCC2C2C2E.toInt()) }
        }
        val prefs = getSharedPreferences("bokeh_ui", MODE_PRIVATE)
        var presa = 0f; var partenza = 0f
        tiraCursori.setOnTouchListener { _, e ->
            when (e.actionMasked) {
                MotionEvent.ACTION_DOWN -> { presa = e.rawY; partenza = bkBox.translationY }
                MotionEvent.ACTION_MOVE -> bkBox.translationY = (partenza + e.rawY - presa).coerceIn(minOf(0f, -bkBox.top.toFloat()), 0f)
                MotionEvent.ACTION_UP -> prefs.edit().putFloat("cursoriY", bkBox.translationY).apply()
            }
            true
        }
        bkBox.translationY = prefs.getFloat("cursoriY", 0f)
        bkBox.addView(tiraCursori, LinearLayout.LayoutParams(dp(72), dp(28)).apply { gravity = Gravity.CENTER_HORIZONTAL })
        bkBox.addView(bkSliderO, LinearLayout.LayoutParams(MP, dp(52)))
        bkBox.addView(bkSliderR, LinearLayout.LayoutParams(MP, dp(52)))
        // B: muovendolo si apre l'anteprima (se era chiusa), così l'effetto si vede subito
        bkSliderB = BokehSlider(this, "B").apply {
            f = bkLvB[6].toFloat()
            onChange = { v ->
                bkLvB[6] = v.toDouble()
                bkSliderLB.f = v
                if (bkOpen == 0 && !bkLightMode) { bkOpen = 1; bkMode = 1; bkPeekLook() }
                bkRefreshSoon()
            }
        }
        bkBox.addView(bkSliderB, LinearLayout.LayoutParams(MP, dp(52)))
        stage.addView(bkBox, FrameLayout.LayoutParams(MP, WC, Gravity.BOTTOM).apply {
            leftMargin = dp(20); rightMargin = dp(20); bottomMargin = dp(14)
        })
        fun edBtn(t: String) = TextView(this).apply {
            text = t; setTextColor(Color.WHITE); textSize = 11f; typeface = Typeface.DEFAULT_BOLD; gravity = Gravity.CENTER
            maxLines = 1; setPadding(dp(4), dp(2), dp(4), dp(2))
            background = GradientDrawable().apply { cornerRadius = dpf(18); setColor(0xCC2C2C2E.toInt()) }
        }
        // gomme: segno + / − grande sopra, scritta piccola sotto
        ModelloProfondita.contesto = applicationContext
        bkMinusBtn = edBtn("").apply { bkSym(this, "−"); setOnClickListener { bkSetEraser(1) } }
        bkPlusBtn = edBtn("").apply { bkSym(this, "+"); setOnClickListener { bkSetEraser(2) } }
        bkSizeBtn = edBtn("").apply { setOnClickListener { bkToggleSize() } }
        bkLightBtn = edBtn("Lights").apply {
            setOnClickListener {
                bkLightMode = !bkLightMode
                if (bkLightMode) { bkRings = true; bkEraserMode = 0; bkLevelsOpen = false; bkPeekLook(); toast("Luci: − toglie, + aggiunge") } else bkEraserMode = 0
                bkClosePreview(); bkApplyEditUi(); bkRequestPreview()
            }
        }
        val undoBtn = edBtn("←").apply {
            textSize = 20f
            setOnClickListener { bkStep(bkStrokes, bkRedo) }
            setOnLongClickListener { bkStrokes.clear(); bkRedo.clear(); bkCur = null; bkClosePreview(); bkPeekLook(); bkRequestPreview(); toast("Ritocchi azzerati"); true }
        }
        val redoBtn = edBtn("→").apply { textSize = 20f; setOnClickListener { bkStep(bkRedo, bkStrokes) } }
        // due righe: in alto Levels e gli strumenti di selezione, sotto le gomme
        bkEdBar = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; visibility = View.GONE }
        bkAimBtn = edBtn("Aim").apply {
            textSize = 12f
            setOnClickListener { bkAim = !bkAim; bkAimMode = 0; bkApplyEditUi(); toast(if (bkAim) "Aim on: the thumb moves the brush from a distance; drag the hook to turn the axis" else "Aim off") }
        }
        bkCopiaBtn = edBtn("Copia").apply {
            setOnClickListener {
                bkLightMode = false; bkCopiaDa = null; bkSetEraser(8)
                if (bkEraserMode == 8) { if (bkOpen == 0) bkTogglePreview(1); toast("Tocca un punto dello sfondo sfocato bene") }
            }
        }
        bkAloneBtn = edBtn("Alone").apply {
            setOnClickListener {
                bkLightMode = false; bkSetEraser(9)
                if (bkEraserMode == 9) { if (bkOpen == 0) bkTogglePreview(1); toast("Tocca o striscia lungo il filo con l'alone") }
            }
        }
        bkFiliBtn = edBtn("Fili").apply { setOnClickListener { bkLightMode = false; bkSetEraser(7) } }
        bkPaintBtn = edBtn("Paint").apply { setOnClickListener { bkPaintToggle() } }
        // finestra Paint: tono (nero..bianco), dimensione, morbidezza; B = sfocatura del nero, M = bordo tra i due livelli
        bkSliderLB = BokehSlider(this, "B").apply { f = 0.81f; onChange = { v -> bkLvB[6] = v.toDouble(); bkSliderB.f = v; bkRefreshSoon() } }
        bkSliderLM = BokehSlider(this, "M").apply { f = 0f; onChange = { v -> bkLvM[2] = v.toDouble(); bkRefreshSoon() } }
        val grip = TextView(this).apply {
            text = "::   drag to move   ::"; setTextColor(0xFFAAAAAA.toInt()); textSize = 11f; gravity = Gravity.CENTER
            var gx = 0f; var gy = 0f
            setOnTouchListener { _, e ->
                when (e.actionMasked) {
                    MotionEvent.ACTION_DOWN -> { gx = e.rawX - bkLevelsBox.translationX; gy = e.rawY - bkLevelsBox.translationY }
                    MotionEvent.ACTION_MOVE -> {
                        val par = bkLevelsBox.parent as? View
                        val pw = par?.width ?: 0; val ph = par?.height ?: 0
                        var nx = e.rawX - gx; var ny = e.rawY - gy
                        if (pw > 0 && ph > 0) {
                            nx = nx.coerceIn(-bkLevelsBox.left.toFloat(), (pw - bkLevelsBox.width - bkLevelsBox.left).toFloat())
                            ny = ny.coerceIn(-bkLevelsBox.top.toFloat(), (ph - bkLevelsBox.height - bkLevelsBox.top).toFloat())
                        }
                        bkLevelsBox.translationX = nx; bkLevelsBox.translationY = ny
                    }
                }
                true
            }
        }
        bkLevelsBox = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; visibility = View.GONE; setPadding(dp(4), dp(2), dp(4), dp(4))
            background = GradientDrawable().apply { cornerRadius = dpf(18); setColor(0xCC1C1C1E.toInt()) }
        }
        bkLevelsBox.addView(grip, LinearLayout.LayoutParams(MP, dp(26)))
        for ((lettera, v0, imposta) in listOf(
                Triple("G", bkGreyF, { v: Float -> bkGreyF = v }),
                Triple("S", bkPSizeF, { v: Float -> bkPSizeF = v; bkAimRefresh() }),
                Triple("F", bkSoftF, { v: Float -> bkSoftF = v })))
            bkLevelsBox.addView(BokehSlider(this, lettera).apply { f = v0; onChange = { v -> imposta(v) } }, LinearLayout.LayoutParams(MP, dp(48)))
        bkLevelsBox.addView(bkSliderOP, LinearLayout.LayoutParams(MP, dp(48)))
        val slRow = LinearLayout(this)
        slRow.addView(bkSliderLB, LinearLayout.LayoutParams(0, dp(48), 1f))
        slRow.addView(bkSliderLM, LinearLayout.LayoutParams(0, dp(48), 1f))
        bkLevelsBox.addView(slRow, LinearLayout.LayoutParams(MP, WC))
        for (riga in listOf<List<TextView>>(listOf(bkPaintBtn, bkFiliBtn, bkCopiaBtn, bkAloneBtn, bkLightBtn, bkAimBtn, undoBtn, redoBtn), listOf(bkMinusBtn, bkPlusBtn, bkSizeBtn))) {
            val row = LinearLayout(this)
            riga.forEach { b ->
                b.setPadding(dp(1), dp(1), dp(1), dp(1))
                row.addView(b, LinearLayout.LayoutParams(0, dp(46), 1f).apply { marginStart = dp(2); marginEnd = dp(2); topMargin = dp(4) })
            }
            bkEdBar.addView(row, LinearLayout.LayoutParams(MP, WC))
        }
        // pulsante mobile: tenuto premuto mostra il risultato, trascinato si sposta
        bkPeekBtn = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; visibility = View.GONE }
        val maniglia = edBtn("≡").apply {
            textSize = 22f
            var lx = 0f; var ly = 0f
            setOnTouchListener { _, e ->
                val v = bkPeekBtn
                if (e.actionMasked == MotionEvent.ACTION_MOVE) {
                    val host = v.parent as View
                    v.translationX = (v.translationX + e.rawX - lx).coerceIn(-v.left.toFloat(), (host.width - v.right).toFloat())
                    v.translationY = (v.translationY + e.rawY - ly).coerceIn(-v.top.toFloat(), (host.height - v.bottom).toFloat())
                }
                lx = e.rawX; ly = e.rawY
                true
            }
        }
        bkModeBtns.clear()
        for (n in 1..1) bkModeBtns.add(edBtn("Preview").apply { textSize = 8f; setPadding(0, 0, 0, 0); setOnClickListener { bkTogglePreview(n) } })
        bkRingBtn = edBtn("◎").apply {
            textSize = 20f
            setOnClickListener { bkRings = !bkRings; bkPeekLook(); bkApplyEditUi(); if (bkOpen != 0) bkRequestPreview() }
        }
        val origBtn = edBtn("ORIG").apply {
            textSize = 11f
            setOnTouchListener { _, e ->
                when (e.actionMasked) {
                    MotionEvent.ACTION_DOWN -> bkShowOrig(true)
                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> bkShowOrig(false)
                }
                true
            }
        }
        val colA = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val colB = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        for (b in listOf(maniglia) + bkModeBtns + origBtn) colA.addView(b, LinearLayout.LayoutParams(dp(46), dp(46)).apply { bottomMargin = dp(4) })
        val prjBtn = edBtn("Project").apply { textSize = 8f; setPadding(0, 0, 0, 0); setOnClickListener { bkProjectMenu() } }
        for (b in listOf(bkRingBtn, prjBtn)) colB.addView(b, LinearLayout.LayoutParams(dp(46), dp(46)).apply { bottomMargin = dp(4) })
        bkPeekBtn.addView(colA); bkPeekBtn.addView(colB, LinearLayout.LayoutParams(WC, WC).apply { marginStart = dp(4) })
        bkSpin = android.widget.ProgressBar(this).apply { isIndeterminate = true; visibility = View.GONE }
        stage.addView(bkSpin, FrameLayout.LayoutParams(dp(44), dp(44), Gravity.CENTER))
        stage.addView(bkPeekBtn, FrameLayout.LayoutParams(WC, WC, Gravity.TOP or Gravity.END).apply { topMargin = dp(12); rightMargin = dp(12) })
        stage.addView(bkLevelsBox, FrameLayout.LayoutParams(MP, WC, Gravity.BOTTOM).apply { leftMargin = dp(8); rightMargin = dp(8); bottomMargin = dp(14) })
        topArea.addView(bkEdBar, FrameLayout.LayoutParams(MP, MP).apply { leftMargin = dp(4); rightMargin = dp(4) })


        msgV = TextView(this).apply {
            setTextColor(Color.WHITE); textSize = 13f; visibility = View.GONE
            setPadding(dp(14), dp(8), dp(14), dp(8))
            background = GradientDrawable().apply { cornerRadius = dpf(16); setColor(0xE61C1C1E.toInt()) }
        }
        stage.addView(msgV, FrameLayout.LayoutParams(WC, WC, Gravity.TOP or Gravity.CENTER_HORIZONTAL).apply { topMargin = dp(8) })

        flashV = View(this).apply { setBackgroundColor(Color.WHITE); alpha = 0f; isClickable = false }
        stage.addView(flashV, FrameLayout.LayoutParams(MP, MP))

        promptV = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            visibility = View.GONE
            setPadding(dp(16), dp(4), dp(4), dp(4))
            background = GradientDrawable().apply { cornerRadius = dpf(22); setColor(0xF01C1C1E.toInt()) }
        }
        promptTxt = TextView(this).apply { text = "Foto salvata"; setTextColor(Color.WHITE); textSize = 14f }
        promptV.addView(promptTxt)
        promptV.addView(TextView(this).apply {
            text = "Apri in Google Foto"; setTextColor(GREEN); textSize = 14f; typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setPadding(dp(14), dp(10), dp(8), dp(10))
            setOnClickListener { lastUri?.let { u -> openPhoto(u) }; promptV.visibility = View.GONE }
        })
        promptV.addView(TextView(this).apply {
            text = "✕"; setTextColor(Color.WHITE); textSize = 16f; gravity = Gravity.CENTER
            setOnClickListener { promptV.visibility = View.GONE }
        }, LinearLayout.LayoutParams(dp(40), dp(40)))
        stage.addView(promptV, FrameLayout.LayoutParams(WC, WC, Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL).apply { bottomMargin = dp(12) })

        root.addView(stage, LinearLayout.LayoutParams(MP, 0, 1f))

        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(14), dp(8), dp(14), dp(14))
        }
        val pile = FrameLayout(this)
        val back = View(this).apply {
            rotation = -9f
            translationX = dpf(1.5f)
            translationY = -dpf(1.5f)
            background = GradientDrawable().apply { cornerRadius = dpf(8); setColor(0xFF0B0B0B.toInt()); setStroke(dp(2), Color.WHITE) }
        }
        pile.addView(back, FrameLayout.LayoutParams(dp(50), dp(50), Gravity.BOTTOM or Gravity.START))
        thumbV = ImageView(this).apply {
            scaleType = ImageView.ScaleType.CENTER_CROP
            setBackgroundColor(0xFF1C1C1E.toInt())
            clipToOutline = true
            outlineProvider = object : ViewOutlineProvider() {
                override fun getOutline(v: View, o: Outline) { o.setRoundRect(0, 0, v.width, v.height, dpf(6)) }
            }
        }
        val frame = FrameLayout(this).apply {
            background = GradientDrawable().apply { cornerRadius = dpf(8); setColor(Color.WHITE) }
            setPadding(dp(2), dp(2), dp(2), dp(2))
            setOnClickListener { lastUri?.let { u -> openPhoto(u) } }
            setOnLongClickListener { bkProjectOpenWindow() }
        }
        frame.addView(thumbV, FrameLayout.LayoutParams(MP, MP))
        pile.addView(frame, FrameLayout.LayoutParams(dp(50), dp(50), Gravity.TOP or Gravity.END))
        val leftBox = FrameLayout(this)
        leftBox.addView(pile, FrameLayout.LayoutParams(dp(62), dp(62), Gravity.CENTER_VERTICAL or Gravity.START))
        bar.addView(leftBox, LinearLayout.LayoutParams(0, dp(80), 1f))

        val triL = Tri(this, true).apply { setOnClickListener { setSide("l") } }
        val triR = Tri(this, false).apply { setOnClickListener { setSide("r") } }
        shutterV = Shutter(this).apply { setOnClickListener { onShutter() } }
        val center = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER }
        center.addView(triL, LinearLayout.LayoutParams(dp(40), dp(48)))
        center.addView(shutterV, LinearLayout.LayoutParams(dp(76), dp(76)).apply { marginStart = dp(18); marginEnd = dp(18) })
        center.addView(triR, LinearLayout.LayoutParams(dp(40), dp(48)))
        bar.addView(center, LinearLayout.LayoutParams(WC, dp(80)))
        val rightBox = FrameLayout(this)
        bokehBtn = ImageView(this).apply {
            scaleType = ImageView.ScaleType.FIT_CENTER
            contentDescription = "Filtro bokeh"
            setOnClickListener { onBokehBtn() }
        }
        rightBox.addView(bokehBtn, FrameLayout.LayoutParams(dp(62), dp(62), Gravity.CENTER_VERTICAL or Gravity.END))
        bar.addView(rightBox, LinearLayout.LayoutParams(0, dp(80), 1f))
        barV = bar
        root.addView(bar, LinearLayout.LayoutParams(MP, WC))

        applyFit()
        setContentView(root)
        root.post { fitHeader() }
        applySide()
        styleIso()
        updateWbUi()
        applyLampFlash()
        setMacro(true)
        onExp(0.5f)
        onFocus(0f, false)
        zoomOffR.run()
    }

    private fun applyCompact() {
        val c = !manualOk && !wbOk
        val vis = if (c) View.GONE else View.VISIBLE
        for (t in isoBtns) t.visibility = vis
        if (topChips.isNotEmpty()) topChips[0].visibility = vis
        wb.visibility = vis
        tvLock.visibility = vis
        wrowV.visibility = if (!c || flashOk) View.VISIBLE else View.GONE
        wrowV.gravity = if (c) Gravity.CENTER_VERTICAL or Gravity.END else Gravity.CENTER_VERTICAL
        compact = c
        tvIsoVal.visibility = if (c) View.VISIBLE else View.GONE
        tvWbc.visibility = if (c) View.VISIBLE else View.GONE
        if (c) { tvTime.text = "TEMPO: —"; refreshCompactChips() }
        for (v in compactSp) v.visibility = if (c) View.VISIBLE else View.GONE
        if (c) {
            tvMacro.layoutParams = LinearLayout.LayoutParams(WC, WC)
            tvTime.layoutParams = LinearLayout.LayoutParams(WC, WC)
            tvTime.gravity = Gravity.CENTER
        } else {
            tvMacro.layoutParams = LinearLayout.LayoutParams(WC, WC).apply { marginStart = dp(8) }
            tvTime.layoutParams = LinearLayout.LayoutParams(0, WC, 1f)
            tvTime.gravity = Gravity.END
        }
        updateWbUi()
        barV.setPadding(dp(14), if (c) dp(2) else dp(8), dp(14), if (c) dp(4) else dp(14))
        fitHeader()
    }

    private fun applyFit() {
        tv.cover = coverFit
        reticle.cover = coverFit
        stage.setBackgroundColor(if (coverFit) Color.BLACK else 0xFF48484C.toInt())
        tv.requestLayout()
        reticle.requestLayout()
    }

    private fun refreshCompactChips() {
        if (!compact) return
        tvIsoVal.text = "ISO: " + (if (isoSeen) lastIso.toString() else "—")
        val ns = lastExp
        tvTime.text = "TEMPO: " + (if (expSeen && ns > 0) "1:" + (1e9 / ns).roundToInt() else "—")
        tvTime.setTextColor(if (expSeen && ns > 33_333_333L) 0xFFFFB300.toInt() else Color.WHITE)
    }

    /** Dimensione del testo della barra in alto: misura i comandi visibili con i loro margini veri, così il tempo resta intero. */
    private fun fitHeader() {
        val spazio = hdrV.width - hdrV.paddingLeft - hdrV.paddingRight
        if (spazio <= 0) return
        val m = Paint(Paint.ANTI_ALIAS_FLAG).apply { typeface = Typeface.DEFAULT_BOLD; textSize = 100f }
        var fisso = dp(2)                                  // piccolo margine di sicurezza
        var total = 0f
        for (i in 0 until hdrV.childCount) {
            val v = hdrV.getChildAt(i)
            if (v.visibility == View.GONE) continue
            val lp = v.layoutParams as LinearLayout.LayoutParams
            fisso += lp.leftMargin + lp.rightMargin
            if (v !is TextView) { fisso += max(0, lp.width); continue }     // ingranaggio; i distanziatori valgono 0
            fisso += v.paddingLeft + v.paddingRight
            val w = when (v) {                             // per i testi che cambiano si riserva il più lungo
                tvTime -> if (compact) "TEMPO: 1:10000" else "1:10000"
                tvIsoVal -> "ISO: 1600"
                else -> v.text.toString()
            }
            total += m.measureText(w) / 100f
        }
        if (total <= 0f) return
        val px = ((spazio - fisso) / total).coerceIn(dpf(8), dpf(13))
        for (t in topChips) t.setTextSize(TypedValue.COMPLEX_UNIT_PX, px)
    }

    private fun setSide(s: String) {
        prefs.edit().putString("side", s).apply()
        applySide()
    }

    private var insT = 0
    private var insB = 0
    private var insL = 0
    private var insR = 0

    private fun fitSliders() {
        if (!::tv.isInitialized || !::stage.isInitialized || tv.width <= 0 || stage.width <= 0) return
        val t = max(0, tv.top)
        val b = max(0, stage.height - tv.bottom)
        val l = max(0, tv.left)
        val r = max(0, stage.width - tv.right)
        if (t == insT && b == insB && l == insL && r == insR) return
        insT = t; insB = b; insL = l; insR = r
        applySide()
    }

    private fun applySide() {
        val left = prefs.getString("side", "l") == "l"
        fun lp(w: Int, m: Int) = FrameLayout.LayoutParams(dp(w), MP, if (left) Gravity.START else Gravity.END).apply {
            topMargin = dp(8) + insT; bottomMargin = dp(8) + insB
            if (left) leftMargin = dp(m) + insL else rightMargin = dp(m) + insR
        }
        sl.layoutParams = lp(64, 70)
        ex.layoutParams = lp(52, 8)
        sl.labelRight = left
        sl.invalidate()
    }

    private fun styleIso() {
        for (t in isoBtns) {
            val i = t.tag as Int
            t.setTextColor(if (i == isoVal) GREEN else Color.WHITE)
            t.alpha = if (i == 0 || isoOk(i)) 1f else 0.3f
        }
    }

    private fun isoOk(i: Int) = manualOk && i in isoMin..isoMax

    private fun setMacro(on: Boolean) {
        macroOn = on
        if (::bokehBtn.isInitialized) bkRefreshIcons()
        tvMacro.setTextColor(if (on) GREEN else Color.WHITE)
        sl.visibility = if (on) View.VISIBLE else View.GONE
        if (!on) { ui.removeCallbacks(zoomOffR); zoomed = false }
        updateReticle()
        update()
        if (on && afAssist) triggerAf()
    }

    private fun updateReticle() {
        if (!::reticle.isInitialized) return
        reticle.visibility = if (macroOn) View.VISIBLE else View.INVISIBLE
        reticle.win = if (zoomed) 0f else 1f / zoomF
        reticle.px = P.x
        reticle.py = P.y
        reticle.invalidate()
    }

    private fun clampP() {
        val h = 0.5f / zoomF
        P.x = P.x.coerceIn(h, 1f - h)
        P.y = P.y.coerceIn(h, 1f - h)
    }

    private var offX = 0f
    private var offY = 0f

    private fun windowHit(e: MotionEvent): Boolean {
        if ((bkStage != 0 && bkStage != 6) || zoomed || !macroOn || !::tv.isInitialized || tv.width <= 0 || tv.height <= 0) return false
        val cx = tv.left + P.x * tv.width
        val cy = tv.top + P.y * tv.height
        val hw = tv.width / zoomF / 2f + dpf(14)
        val hh = tv.height / zoomF / 2f + dpf(14)
        return abs(e.x - cx) <= hw && abs(e.y - cy) <= hh
    }

    private fun grabOffset(e: MotionEvent) {
        if (tv.width <= 0 || tv.height <= 0) return
        if (windowHit(e)) {
            offX = P.x - (e.x - tv.left) / tv.width
            offY = P.y - (e.y - tv.top) / tv.height
        } else {
            offX = 0f
            offY = 0f
        }
    }

    private fun movePoint(e: MotionEvent) {
        if (!macroOn || tv.width <= 0 || tv.height <= 0) return
        P.x = (e.x - tv.left) / tv.width + offX
        P.y = (e.y - tv.top) / tv.height + offY
        clampP()
        updateReticle()
    }

    private fun toast(t: String) {
        ui.post {
            msgV.text = t
            msgV.visibility = View.VISIBLE
            ui.removeCallbacks(hideMsg)
            ui.postDelayed(hideMsg, 3500)
        }
    }

    private fun showTime(ns: Long) {
        if (compact) { refreshCompactChips(); return }
        if (ns <= 0) return
        tvTime.text = "1:" + (1e9 / ns).roundToInt()
        tvTime.setTextColor(if (ns > 33_333_333L) 0xFFFFB300.toInt() else Color.WHITE)
    }

    // =====================================================================
    // Controlli: fuoco, esposizione, ISO, bianco
    // =====================================================================
    private fun fmtCm(cm: Float, dec: Boolean): String =
        if (dec || (cm < 10f && abs(cm - cm.roundToInt()) >= 0.05f)) String.format(Locale.US, "%.1f", cm)
        else cm.roundToInt().toString()

    private fun onFocus(f: Float, user: Boolean = true) {
        focusD = when {
            !manualFocus -> 0f
            else -> 1f + f * (effMin - 1f)
        }
        sl.label = if (!manualFocus) "AF" else fmtCm(100f / focusD, false) + " cm"
        sl.invalidate()
        if (macroOn && user) zoomOn()
        update()
    }

    private fun updateEnds() {
        if (!manualFocus) {
            sl.topText = ""
            sl.botText = ""
        } else {
            sl.topText = "100 cm"
            sl.botText = fmtCm(100f / effMin, false) + " cm"
        }
        sl.invalidate()
    }

    private fun toggleBig() {
        big = !big
        sl.dotOn = big
        clampP()
        if (big) zoomOn() else updateReticle()
        update()
    }

    private fun setMinMul(i: Int) {
        val d = if (focusD > 0f) focusD else 1f
        minMul = MULS[i]
        prefs.edit().putInt("minf", i).apply()
        sl.f = ((d - 1f) / (effMin - 1f)).coerceIn(0f, 1f)
        updateEnds()
        onFocus(sl.f, false)
        clampP()
        updateReticle()
        update()
        if (dlg?.isShowing == true) settingsBox?.let { fillSettings(it) }
    }

    private fun zoomLine(): String {
        val z = String.format(Locale.US, "%.1f", maxZoom)
        return if (maxZoom >= 10f) "Zoom: 5× e 10× (massimo del telefono $z×)"
        else "Zoom: 5× e $z× (limite del telefono: non arriva a 10×)"
    }

    private fun focusLine(): String {
        if (!macroOn) {
            val gotStr = if (gotFocusD > 0.01f) {
                " · misurato " + String.format(Locale.US, "%.1f", 100f / gotFocusD) +
                    " cm (" + String.format(Locale.US, "%.2f", gotFocusD) + "D)"
            } else " · distanza non letta"
            return "Fuoco: AF normale (stato $afState)$gotStr"
        }
        if (!manualFocus) return if (afModeOk) "Fuoco: autofocus a scatto singolo (tocca per mettere a fuoco)" else "Fuoco: autofocus"
        val req = if (focusD > 0f) 100f / focusD else 0f
        val got = if (gotFocusD > 0f) 100f / gotFocusD else 0f
        val lim = focusD > minFocus * 1.02f && gotFocusD < focusD * 0.97f
        return "Fuoco: richiesto " + String.format(Locale.US, "%.1f", req) + " cm · applicato " +
            String.format(Locale.US, "%.1f", got) + " cm" + (if (lim) "  ← limitato dal telefono" else "")
    }

    private fun flashStateName(st: Int): String = when (st) {
        CaptureResult.FLASH_STATE_UNAVAILABLE -> "UNAVAILABLE (non disponibile)"
        CaptureResult.FLASH_STATE_CHARGING -> "CHARGING (in carica)"
        CaptureResult.FLASH_STATE_READY -> "READY (pronto ma non scattato)"
        CaptureResult.FLASH_STATE_FIRED -> "FIRED (scattato!)"
        CaptureResult.FLASH_STATE_PARTIAL -> "PARTIAL (parziale)"
        -1 -> "nessuno scatto ancora"
        else -> "stato $st"
    }

    private fun flashLine(): String {
        if (!flashOk) return "Flash LED: non presente"
        val distInfo = " · luminosità " + String.format(Locale.US, "%+.0f", flashAdj) + " EV"
        return "Flash ultimo scatto: " + flashStateName(lastFlashState) + " · modo: " + lastFlashStrategy + distInfo +
            "\nMisura preliminare: " + precapInfo
    }

    private var zoomHint = false
    @Volatile private var shotWasZoomed = false

    private fun restoreZoom() {
        if (!shotWasZoomed) return
        shotWasZoomed = false
        ui.post { if (macroOn) { zoomed = true; updateReticle(); update() } }
    }

    private fun zoomOn() {
        if (afAssist && !zoomHint) { zoomHint = true; toast("Tocca = mette a fuoco · doppio tocco = esci dallo zoom") }
        zoomed = true
        ui.removeCallbacks(zoomOffR)
        updateReticle()
    }

    private fun onExp(f: Float) {
        val lo = if (isoVal == 0) aeMin else -2f
        val hi = if (isoVal == 0) aeMax else 2f
        var e = if (f <= 0.5f) hi * (1 - f * 2) else lo * ((f - 0.5f) * 2)
        if (isoVal == 0 && aeStep > 0f) e = (e / aeStep).roundToInt() * aeStep
        exEv = e
        ex.label = if (abs(e) < 0.04f) "0" else String.format(Locale.US, "%+.1f", e)
        ex.invalidate()
        if (isoVal != 0) showTime(curTimeNs())
        update()
    }

    private fun effectiveFlashDiopters(): Float {
        if (macroOn && manualFocus && focusD > 0f) return focusD
        return gotFocusD
    }

    /** EV da togliere all'esposizione dello scatto con flash (negativo = si aggiunge luce). */
    private fun flashCutNow(): Float = -flashAdj

    private fun curTimeNs(): Long {
        val t = (t0 * 2.0.pow((exEv - (if (flashSeq) flashCutNow() else 0f)).toDouble())).toLong()
        return if (expMax > expMin) t.coerceIn(expMin, expMax) else t
    }

    private fun setIso(i: Int) {
        if (i != 0 && !isoOk(i)) return
        if (i != 0) {
            val t = lastExp.toDouble() * lastIso / i
            t0 = if (expMax > expMin) t.coerceIn(expMin.toDouble(), expMax.toDouble()) else t
        }
        if (exLock) { exLock = false; applyExLock() }
        isoVal = i
        ex.f = 0.5f
        if (i == 0) tvTime.text = "1:—"
        onExp(0.5f)
        styleIso()
    }

    private fun onWb(f: Float) {
        if (!wbOk) {
            wb.f = 0.5f
            wb.invalidate()
            toast("Questo telefono non permette di regolare il bianco")
            return
        }
        wbShift = (f - 0.5f) * 2f
        updateWbUi()
        update()
    }

    private fun wbAuto() {
        wbLockBtn = false
        wbShift = 0f
        wb.f = 0.5f
        wb.invalidate()
        updateWbUi()
        update()
    }

    private fun updateWbUi() {
        val locked = wbLockBtn || wbShift != 0f
        tvLock.setTextColor(if (locked) GREEN else Color.WHITE)
        tvWbc.setTextColor(if (wbLockBtn) GREEN else Color.WHITE)
    }

    private fun toggleWbLock() {
        val locked = wbLockBtn || wbShift != 0f
        if (locked) wbAuto() else { wbLockBtn = true; updateWbUi(); update() }
    }

    private fun toggleExLock() {
        if (!exLock && isoVal == 0 && !aeLockOk) {
            toast("Questo telefono non permette di bloccare l'esposizione")
            return
        }
        exLock = !exLock
        applyExLock()
        update()
    }

    private fun applyExLock() {
        ex.frozen = exLock
        ex.thumbOn = exLock
        ex.invalidate()
    }

    private fun toggleLamp() {
        if (!flashOk) return
        lampOn = !lampOn
        applyLampFlash()
        update()
    }

    private fun toggleFlash() {
        if (!flashOk) return
        flashOn = !flashOn
        prefs.edit().putBoolean("flash", flashOn).apply()
        applyLampFlash()
        update()
    }

    private fun applyLampFlash() {
        if (!::lampBtn.isInitialized) return
        if (!flashOk) lampOn = false
        val vis = if (flashOk) View.VISIBLE else View.GONE
        lampBtn.visibility = vis
        flashBtn.visibility = vis
        lampBtn.setImageResource(if (lampOn) R.drawable.lamp_open else R.drawable.lamp_close)
        flashBtn.setImageResource(if (flashOn) R.drawable.flash_open else R.drawable.flash_close)
    }

    // =====================================================================
    // Camera2
    // =====================================================================
    @SuppressLint("MissingPermission")
    private fun openCamera() {
        if (cam != null || opening || bg == null) return
        if (!has(Manifest.permission.CAMERA)) return
        val mgr = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        try {
            val backs = mgr.cameraIdList.filter {
                mgr.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING) == CameraMetadata.LENS_FACING_BACK
            }
            if (backs.isEmpty()) { toast("Nessuna fotocamera posteriore"); return }
            camId = if ("0" in backs) "0" else backs[0]
            readCaps(mgr.getCameraCharacteristics(camId))
            opening = true
            mgr.openCamera(camId, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) { cam = d; opening = false; createSession() }
                override fun onDisconnected(d: CameraDevice) { d.close(); cam = null; session = null; opening = false }
                override fun onError(d: CameraDevice, err: Int) {
                    d.close(); cam = null; session = null; opening = false
                    toast("Errore fotocamera ($err)")
                }
            }, bg)
        } catch (e: Exception) {
            opening = false
            toast("Camera: ${e.message}")
        }
    }

    private fun readCaps(ch: CameraCharacteristics) {
        val map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
        jpeg = map.getOutputSizes(ImageFormat.JPEG).maxByOrNull { it.width.toLong() * it.height }!!
        val ar = jpeg.width.toDouble() / jpeg.height
        val ps = map.getOutputSizes(SurfaceTexture::class.java).filter { it.width <= 1920 }
        prev = ps.filter { abs(it.width.toDouble() / it.height - ar) < 0.02 }
            .maxByOrNull { it.width.toLong() * it.height }
            ?: ps.maxByOrNull { it.width.toLong() * it.height }!!
        arr = ch.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)!!
        sensorOri = ch.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
        maxZoom = ch.get(CameraCharacteristics.SCALER_AVAILABLE_MAX_DIGITAL_ZOOM) ?: 1f
        minFocus = ch.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
        manualFocus = minFocus > 1f
        afMacroOk = ch.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)
            ?.contains(CameraMetadata.CONTROL_AF_MODE_MACRO) == true
        afAutoOk = ch.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)
            ?.contains(CameraMetadata.CONTROL_AF_MODE_AUTO) == true
        maxAfRegions = ch.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0
        val caps = ch.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
        manualOk = caps?.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR) == true
        wbOk = caps?.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_POST_PROCESSING) == true
        awbLockOk = if (Build.VERSION.SDK_INT >= 23) ch.get(CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE) == true else true
        aeLockOk = if (Build.VERSION.SDK_INT >= 23) ch.get(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE) == true else true
        aeAlwaysFlashOk = ch.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_MODES)
            ?.contains(CameraMetadata.CONTROL_AE_MODE_ON_ALWAYS_FLASH) == true
        ch.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)?.let { isoMin = it.lower; isoMax = it.upper }
        ch.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)?.let { expMin = it.lower; expMax = it.upper }
        aeStep = ch.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.toFloat() ?: 0f
        ch.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE)?.let {
            aeIdxMin = it.lower; aeIdxMax = it.upper
            aeMin = it.lower * aeStep; aeMax = it.upper * aeStep
        }
        flashOk = ch.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
        val lvl = when (ch.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)) {
            CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY -> "LEGACY"
            CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_LIMITED -> "LIMITED"
            CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_FULL -> "FULL"
            CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_3 -> "LEVEL_3"
            else -> "?"
        }
        diag = "Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})\n" +
            "Fotocamera principale ID $camId: Camera2 livello $lvl · ${jpeg.width}×${jpeg.height}\n" +
            "Fuoco manuale: " + (if (manualFocus) "sì, minimo dichiarato " + String.format(Locale.US, "%.1f", 100f / minFocus) + " cm" else if (afModeOk) "NO (uso autofocus a scatto singolo)" else "NO (resta autofocus)") + "\n" +
            "ISO manuale: " + (if (manualOk) "sì ($isoMin–$isoMax)" else "NO") + "  ·  bianco manuale: " + (if (wbOk) "sì" else "NO") + "\n" +
            "Flash/lampada: " + (if (flashOk) "disponibili (ALWAYS_FLASH: ${if (aeAlwaysFlashOk) "sì" else "NO"})" else "NO (il telefono non ha il LED)")

        runOnUiThread {
            tv.setAspect(prev.height, prev.width)
            reticle.setAspect(prev.height, prev.width)
            applyCompact()
            applyLampFlash()
            wb.alpha = if (wbOk) 1f else 0.35f
            styleIso()
            sl.showDot = manualFocus || afModeOk
            updateEnds()
            onFocus(sl.f, false)
            onExp(ex.f)
            updateReticle()
            bkRefreshIcons()
            if (!manualFocus) {
                if (afModeOk) { toast("Niente fuoco manuale: uso l'autofocus. Tocca l'anteprima per mettere a fuoco"); triggerAf() }
                else toast("Questo telefono non permette il fuoco manuale")
            }
        }
    }

    private fun createSession() {
        val c = cam ?: return
        if (session != null || creating) return
        val st = tv.surfaceTexture ?: return
        creating = true
        try {
            st.setDefaultBufferSize(prev.width, prev.height)
            val ps = Surface(st)
            pSurface = ps
            reader?.close()
            val r = ImageReader.newInstance(jpeg.width, jpeg.height, ImageFormat.JPEG, 2)
            r.setOnImageAvailableListener({ rd -> onImage(rd) }, bg)
            reader = r
            @Suppress("DEPRECATION")
            c.createCaptureSession(listOf(ps, r.surface), object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) { session = s; creating = false; update() }
                override fun onConfigureFailed(s: CameraCaptureSession) { creating = false; toast("Sessione fotocamera non riuscita") }
            }, bg)
        } catch (e: Exception) {
            creating = false
            toast("Sessione: ${e.message}")
        }
    }

    private fun closeCamera() {
        try { session?.close() } catch (e: Exception) {}
        session = null
        try { cam?.close() } catch (e: Exception) {}
        cam = null
        try { reader?.close() } catch (e: Exception) {}
        reader = null
        pSurface = null
        opening = false
        creating = false
    }

    private fun toSensor(dx: Float, dy: Float): Pair<Float, Float> = when (sensorOri) {
        90 -> Pair(dy, 1f - dx)
        180 -> Pair(1f - dx, 1f - dy)
        270 -> Pair(1f - dy, dx)
        else -> Pair(dx, dy)
    }

    private fun cropFor(z: Float): Rect {
        val w = arr.width() / z
        val h = arr.height() / z
        val (sx, sy) = toSensor(P.x, P.y)
        val l = (arr.left + sx * arr.width() - w / 2).coerceIn(arr.left.toFloat(), arr.right - w)
        val t = (arr.top + sy * arr.height() - h / 2).coerceIn(arr.top.toFloat(), arr.bottom - h)
        return Rect(l.toInt(), t.toInt(), (l + w).toInt(), (t + h).toInt())
    }

    private fun fill(b: CaptureRequest.Builder, zoom: Boolean) {
        b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
        if (macroOn && manualFocus) {
            b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
            b.set(CaptureRequest.LENS_FOCUS_DISTANCE, if (bkForceD > 0f) bkForceD else focusD)
        } else if (afAssist) {
            b.set(CaptureRequest.CONTROL_AF_MODE, afModeVal)
            if (maxAfRegions > 0 && arr.width() > 16 && arr.height() > 16) {
                val (sx, sy) = toSensor(P.x, P.y)
                val rw = arr.width() / 8
                val rh = arr.height() / 8
                val x = (arr.left + sx * arr.width() - rw / 2f).toInt().coerceIn(arr.left, arr.right - rw)
                val y = (arr.top + sy * arr.height() - rh / 2f).toInt().coerceIn(arr.top, arr.bottom - rh)
                b.set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(MeteringRectangle(x, y, rw, rh, MeteringRectangle.METERING_WEIGHT_MAX)))
            }
        } else {
            b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
        }
        val wantFlashAe = flashOk && flashSeq && !flashTorchSeq && !lampOn && isoVal == 0 && aeAlwaysFlashOk
        if (isoVal == 0) {
            b.set(
                CaptureRequest.CONTROL_AE_MODE,
                if (wantFlashAe) CameraMetadata.CONTROL_AE_MODE_ON_ALWAYS_FLASH
                else CameraMetadata.CONTROL_AE_MODE_ON
            )
            val ev = exEv - (if (flashSeq) flashCutNow() else 0f)
            val idx = if (aeStep > 0f) (ev / aeStep).roundToInt().coerceIn(aeIdxMin, aeIdxMax) else 0
            b.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, idx)
            if (exLock && aeLockOk && !flashSeq) b.set(CaptureRequest.CONTROL_AE_LOCK, true)
        } else {
            b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
            b.set(CaptureRequest.SENSOR_SENSITIVITY, isoVal)
            b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, curTimeNs())
        }
        val g = baseG
        val t = baseT
        if (wbOk && wbShift != 0f && g != null && t != null) {
            usedManual = true
            val w = 1.6.pow(wbShift.toDouble()).toFloat()
            b.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_OFF)
            b.set(CaptureRequest.COLOR_CORRECTION_MODE, CameraMetadata.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX)
            b.set(CaptureRequest.COLOR_CORRECTION_GAINS, RggbChannelVector(g.red * w, g.greenEven, g.greenOdd, g.blue / w))
            b.set(CaptureRequest.COLOR_CORRECTION_TRANSFORM, t)
        } else {
            usedManual = false
            b.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
            if (wbLockBtn && awbLockOk) b.set(CaptureRequest.CONTROL_AWB_LOCK, true)
        }
        if (flashOk && (lampOn || (flashSeq && flashTorchSeq))) {
            b.set(CaptureRequest.FLASH_MODE, CameraMetadata.FLASH_MODE_TORCH)
        } else if (!wantFlashAe) {
            b.set(CaptureRequest.FLASH_MODE, CameraMetadata.FLASH_MODE_OFF)
        }
        if (zoom && macroOn) b.set(CaptureRequest.SCALER_CROP_REGION, cropFor(zoomF))
    }

    private val prevCb = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, res: TotalCaptureResult) {
            lensMoving = res.get(CaptureResult.LENS_STATE) == CameraMetadata.LENS_STATE_MOVING
            res.get(CaptureResult.CONTROL_AF_STATE)?.let { afState = it }
            res.get(CaptureResult.CONTROL_AE_STATE)?.let { aeState = it }
            precapStep(res.get(CaptureResult.CONTROL_AE_STATE))
            res.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.let { lastExp = it; expSeen = true }
            res.get(CaptureResult.SENSOR_SENSITIVITY)?.let { lastIso = it; isoSeen = true }
            res.get(CaptureResult.LENS_FOCUS_DISTANCE)?.let { rawD ->
                if (rawD >= 0f && rawD <= 25f) {
                    // Filtra i salti bruschi quando la lente è in movimento o in transizione
                    gotFocusD = if (gotFocusD <= 0.01f || lensMoving) rawD
                    else gotFocusD * 0.65f + rawD * 0.35f
                }
            }
            if (!usedManual) {
                res.get(CaptureResult.COLOR_CORRECTION_GAINS)?.let { baseG = it }
                res.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)?.let { baseT = it }
            }
            val n = System.currentTimeMillis()
            if (isoVal == 0 && n - lblT > 400) {
                lblT = n
                val e = lastExp
                ui.post { if (isoVal == 0) showTime(e) }
            }
        }
    }

    private fun triggerAf() {
        val h = bg ?: return
        h.post {
            try {
                val s = session ?: return@post
                val c = cam ?: return@post
                val ps = pSurface ?: return@post
                if (!afAssist) return@post
                val b = c.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                b.addTarget(ps)
                fill(b, zoomed)
                b.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_START)
                afState = -1
                s.capture(b.build(), prevCb, bg)
            } catch (e: Exception) {
            }
        }
    }

    private fun focusThenFire() {
        if (!afAssist) { waitLens(0); return }
        if (afState == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED && !shotWasZoomed) { waitLens(0); return }
        triggerAf()
        bg?.postDelayed({ waitAf(0) }, 400)
    }

    private fun waitAf(n: Int) {
        val done = afState == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED ||
            afState == CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED
        if (!done && n < 21) bg?.postDelayed({ waitAf(n + 1) }, 100) else waitLens(0)
    }

    private fun update() {
        val h = bg ?: return
        if (pend) return
        pend = true
        h.post {
            pend = false
            try {
                val s = session ?: return@post
                val c = cam ?: return@post
                val ps = pSurface ?: return@post
                val b = c.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                b.addTarget(ps)
                fill(b, zoomed)
                s.setRepeatingRequest(b.build(), prevCb, bg)
            } catch (e: Exception) {
            }
        }
    }

    // =====================================================================
    // Scatto e salvataggio
    // =====================================================================
    private fun shoot() {
        if (bkStage != 0) return        // con il bokeh aperto nessun nuovo scatto (nemmeno a rumore)
        if (busy && System.currentTimeMillis() - busySince > 6000) busy = false
        if (busy || session == null || cam == null) {
            vShot = "ignorato (già in corso: $busy, sessione: ${session != null}, camera: ${cam != null})"
            return
        }
        busy = true
        busySince = System.currentTimeMillis()
        vShot = "avviato"
        if (bkActive()) bkStart1()
        flashV.alpha = 0.7f
        flashV.animate().alpha(0f).setDuration(250).start()
        if (afAssist && zoomed) {
            shotWasZoomed = true
            zoomed = false
            updateReticle()
            update()
        }
        if (!macroOn) {
            bg?.postDelayed({ preCapture() }, 80L)
            return
        }
        val wait = if (shotWasZoomed) 300L else 0L
        bg?.postDelayed({ focusThenFire() }, wait)
    }

    private fun waitLens(n: Int) {
        if (lensMoving && n < 10) bg?.postDelayed({ waitLens(n + 1) }, 80) else preCapture()
    }

    private fun preCapture() {
        if (!(flashOk && flashOn && !lampOn)) {
            lastFlashStrategy = "spento"
            fire()
            return
        }
        // Flash vero solo con ISO automatico e AE_MODE_ON_ALWAYS_FLASH; in tutti gli altri casi (o se scelta nelle impostazioni) torcia.
        val real = flashMode == 0 && isoVal == 0 && aeAlwaysFlashOk && bkStage == 0
        flashTorchSeq = !real
        flashSeq = true
        if (real) {
            lastFlashStrategy = "flash vero: ALWAYS_FLASH + misura preliminare sincronizzata"
            triggerAePrecapture()
        } else {
            lastFlashStrategy = if (isoVal != 0) "torcia + esposizione manuale" else "torcia + esposizione automatica"
            precapInfo = "non usata (torcia)"
            update()
            if (isoVal == 0) bg?.postDelayed({ waitTorchAe(0) }, TORCH_SETTLE_MS)
            else bg?.postDelayed({ fire() }, 300L)
        }
    }

    /** Torcia accesa: aspetta che l'esposizione automatica si sia assestata sulla scena illuminata, poi scatta. */
    private fun waitTorchAe(n: Int) {
        val done = aeState == CaptureResult.CONTROL_AE_STATE_CONVERGED ||
            aeState == CaptureResult.CONTROL_AE_STATE_LOCKED
        if (!done && n < 15) bg?.postDelayed({ waitTorchAe(n + 1) }, 100L)
        else bg?.postDelayed({ fire() }, 100L)
    }

    /**
     * Flash vero. 1) imposto esposizione (con il taglio EV) e ALWAYS_FLASH, 2) dopo un attimo mando il trigger della
     * misura preliminare (pre-lampo), 3) scatto SUBITO quando il telefono dichiara la misura finita, senza toccare altro.
     * Prima si scattava appena si vedeva uno stato AE «vecchio» (CONVERGED/FLASH_REQUIRED): la foto partiva a metà del
     * pre-lampo, con potenza sbagliata (bruciata) o senza lampo (buia).
     */
    private fun triggerAePrecapture() {
        try {
            val c = cam ?: run { fire(); return }
            val s = session ?: run { fire(); return }
            val ps = pSurface ?: run { fire(); return }
            val rep = c.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
            rep.addTarget(ps)
            fill(rep, zoomed)
            s.setRepeatingRequest(rep.build(), prevCb, bg)
        } catch (e: Exception) {
            fire()
            return
        }
        bg?.postDelayed({ sendPrecaptureTrigger() }, 250L)
    }

    private fun sendPrecaptureTrigger() {
        try {
            val c = cam ?: run { fire(); return }
            val s = session ?: run { fire(); return }
            val ps = pSurface ?: run { fire(); return }
            val trig = c.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
            trig.addTarget(ps)
            fill(trig, zoomed)
            trig.set(CaptureRequest.CONTROL_AE_PRECAPTURE_TRIGGER, CameraMetadata.CONTROL_AE_PRECAPTURE_TRIGGER_START)
            val tok = ++precapToken
            precapT0 = System.currentTimeMillis()
            precapSeenMs = 0L
            precapInfo = "in corso…"
            aeState = -1
            precapPhase = 1
            s.capture(trig.build(), prevCb, bg)
            bg?.postDelayed({
                if (precapToken == tok && precapPhase != 0) {
                    precapInfo = "TIMEOUT in fase $precapPhase (1 = il telefono non è mai entrato in PRECAPTURE) dopo " +
                        (System.currentTimeMillis() - precapT0) + " ms"
                    precapPhase = 0
                    fire()
                }
            }, PRECAP_TIMEOUT_MS)
        } catch (e: Exception) {
            precapPhase = 0
            precapInfo = "errore: ${e.message}"
            fire()
        }
    }

    /** Chiamata a ogni risultato della camera: segue la misura preliminare e scatta appena è davvero finita. */
    private fun precapStep(st: Int?) {
        val ph = precapPhase
        if (ph == 0) return
        val dt = System.currentTimeMillis() - precapT0
        if (st == null) {
            precapPhase = 0
            precapInfo = "il telefono non riporta lo stato AE → attesa fissa"
            bg?.postDelayed({ fire() }, 900L)
            return
        }
        if (ph == 1) {
            if (st == CaptureResult.CONTROL_AE_STATE_PRECAPTURE) { precapPhase = 2; precapSeenMs = dt }
        } else if (st != CaptureResult.CONTROL_AE_STATE_PRECAPTURE) {
            precapPhase = 0
            precapInfo = "ok · iniziata dopo $precapSeenMs ms, finita dopo $dt ms"
            fire()
        }
    }

    private fun cancelPrecapture() {
        if (Build.VERSION.SDK_INT < 23) return
        try {
            val c = cam ?: return
            val s = session ?: return
            val ps = pSurface ?: return
            val b = c.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
            b.addTarget(ps)
            fill(b, zoomed)
            b.set(CaptureRequest.CONTROL_AE_PRECAPTURE_TRIGGER, CameraMetadata.CONTROL_AE_PRECAPTURE_TRIGGER_CANCEL)
            s.capture(b.build(), prevCb, bg)
        } catch (e: Exception) {
        }
    }

    private fun endFlash() {
        if (!flashSeq) return
        val wasTorch = flashTorchSeq
        flashSeq = false
        flashTorchSeq = false
        precapPhase = 0
        update()
        if (!wasTorch) cancelPrecapture()
    }

    private fun fire(second: Boolean = false) {
        try {
            val c = cam ?: throw IllegalStateException("camera chiusa")
            val s = session ?: throw IllegalStateException("sessione chiusa")
            val rd = reader ?: throw IllegalStateException("reader chiuso")
            val b = c.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE)
            b.addTarget(rd.surface)
            fill(b, false)
            if (second) bkApplyLocks(b)
            // flash/torcia: fill() imposta già gli stessi parametri dell'anteprima (ALWAYS_FLASH oppure TORCH), così lo scatto
            // non cambia nulla rispetto alla misura appena fatta.
            b.set(CaptureRequest.JPEG_QUALITY, 100.toByte())
            if (!second) lastJpegOri = (sensorOri + devOri) % 360
            b.set(CaptureRequest.JPEG_ORIENTATION, lastJpegOri)
            val first = bkStage == 1 && !second
            s.capture(b.build(), object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, res: TotalCaptureResult) {
                    val fst = res.get(CaptureResult.FLASH_STATE) ?: CaptureResult.FLASH_STATE_UNAVAILABLE
                    lastFlashState = fst
                    if (flashSeq && !flashTorchSeq && fst != CaptureResult.FLASH_STATE_FIRED) {
                        toast("Flash non scattato: ${flashStateName(fst)} · prova «Torcia» nelle impostazioni")
                    }
                    if (first) bkStoreResult(res)
                    if (bkStage != 0) return          // con il filtro bokeh flash e zoom si chiudono a fine procedura
                    if (vShot == "avviato") vShot = "scatto eseguito, salvo…"
                    endFlash()
                    restoreZoom()
                }
                override fun onCaptureFailed(s: CameraCaptureSession, r: CaptureRequest, f: CaptureFailure) {
                    if (bkStage != 0) { bkShotFailed(); return }
                    busy = false
                    endFlash()
                    restoreZoom()
                    vShot = "scatto fallito"
                    toast("Scatto non riuscito")
                }
            }, bg)
        } catch (e: Exception) {
            if (bkStage != 0) { bkShotFailed(); return }
            busy = false
            endFlash()
            restoreZoom()
            vShot = "errore: ${e.message}"
            toast("Scatto: ${e.message}")
        }
    }

    private fun onImage(r: ImageReader) {
        val img = r.acquireNextImage()
        if (img == null) {
            vShot = "immagine nulla"
            if (bkStage != 0) bkShotFailed() else busy = false
            return
        }
        val buf = img.planes[0].buffer
        val bytes = ByteArray(buf.remaining())
        buf.get(bytes)
        img.close()
        when (bkStage) {
            1 -> { bkFocusBytes = bytes; bkFocusOri = lastJpegOri; bkStage = 2; bkStartSecond() }
            2 -> { bkBgBytes = bytes; ui.post { bkRaccogli() } }
            else -> finishSave(bytes, lastJpegOri)
        }
    }

    private fun finishSave(bytes: ByteArray, ori: Int) {
        val uri = try { saveJpeg(bytes) } catch (e: Exception) { null }
        val th = makeThumb(bytes, ori)
        vShot = if (uri == null) "salvataggio fallito" else "foto salvata"
        runOnUiThread {
            busy = false
            if (uri == null) toast("Salvataggio non riuscito") else {
                lastUri = uri
                if (th != null) thumbV.setImageBitmap(th)
                promptTxt.text = "Foto salvata"
                promptV.visibility = View.VISIBLE
                ui.removeCallbacks(hidePrompt)
                ui.postDelayed(hidePrompt, 7000)
            }
        }
    }

    private fun makeThumb(b: ByteArray, deg: Int): Bitmap? = try {
        val o = BitmapFactory.Options().apply { inSampleSize = 16 }
        val bm = BitmapFactory.decodeByteArray(b, 0, b.size, o)
        val m = Matrix().apply { postRotate(deg.toFloat()) }
        Bitmap.createBitmap(bm, 0, 0, bm.width, bm.height, m, true)
    } catch (e: Exception) {
        null
    }

    private fun saveJpeg(bytes: ByteArray, nameIn: String? = null): Uri? {
        val name = nameIn ?: ("MACRO_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + ".jpg")

        val tree = prefs.getString("tree", null)
        if (tree != null) {
            try {
                val t = Uri.parse(tree)
                val parent = DocumentsContract.buildDocumentUriUsingTree(t, DocumentsContract.getTreeDocumentId(t))
                val doc = DocumentsContract.createDocument(contentResolver, parent, "image/jpeg", name)
                if (doc != null) {
                    contentResolver.openOutputStream(doc)!!.use { it.write(bytes) }
                    return doc
                }
            } catch (e: Exception) {
                toast("Cartella non accessibile: salvo in DCIM/Macro")
            }
        }

        if (Build.VERSION.SDK_INT >= 29) {
            val cv = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, name)
                put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg")
                put(MediaStore.MediaColumns.RELATIVE_PATH, "DCIM/Macro")
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
            val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv) ?: return null
            contentResolver.openOutputStream(uri)!!.use { it.write(bytes) }
            val done = ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }
            contentResolver.update(uri, done, null, null)
            return uri
        } else {
            @Suppress("DEPRECATION")
            val dir = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DCIM), "Macro")
            dir.mkdirs()
            val f = File(dir, name)
            f.writeBytes(bytes)
            val cv = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, name)
                put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                @Suppress("DEPRECATION")
                put(MediaStore.Images.Media.DATA, f.absolutePath)
            }
            return contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv)
        }
    }

    // =====================================================================
    // Filtro bokeh
    // =====================================================================
    private fun bkActive(): Boolean = bokehOn && bkEngineOk && macroOn && manualFocus && bkStage == 0

    /** Pulsante di scatto (anche quello del cursore del fuoco): scatta, oppure salva se siamo in regolazione. */
    private fun bkAggiungiAncora() {
        val (sx, sy) = toSensor(P.x, P.y)
        bkAncore.add(sx); bkAncore.add(sy); bkAncore.add(focusD); bkAncore.add(0.5f / zoomF)
    }

    /** Dopo i due scatti: ogni pressione dello scatto registra un altro riquadro con la sua distanza; Invia conclude. */
    private fun bkRaccogli() {
        if (bkStage != 2) return
        bkStage = 6
        bkForceD = 0f
        endFlash(); restoreZoom()
        busy = false
        update()                                             // la lente torna al cursore del fuoco
        val b = bkInviaBtn ?: TextView(this).apply {
            textSize = 13f; setTextColor(Color.WHITE); gravity = Gravity.CENTER
            setPadding(dp(16), 0, dp(16), 0)
            background = GradientDrawable().apply { cornerRadius = dpf(17); setColor(0xF02E7D32.toInt()) }
            setOnClickListener { bkInvia() }
            bkBottomRow.addView(this, LinearLayout.LayoutParams(WC, dp(34)).apply { marginStart = dp(4); marginEnd = dp(4) })
            bkInviaBtn = this
        }
        b.text = "Invia (1)"; b.visibility = View.VISIBLE; bkBottomRow.bringToFront()
        bkRefreshIcons()
        toast("Metti il riquadro su altri oggetti, metti a fuoco e premi lo scatto. Poi Invia.")
    }

    private fun bkInvia() {
        if (bkStage != 6) return
        bkInviaBtn?.visibility = View.GONE
        bkStage = 2
        bkAutoSaveShot()
        bkRefreshIcons()
    }

    private fun onShutter() {
        if (bkStage == 6) {                                  // non si scatta: si registra il riquadro
            bkAggiungiAncora()
            val n = bkAncore.size / 4
            bkInviaBtn?.text = "Invia ($n)"
            toast("Riquadro $n: " + (if (focusD > 0f) "${Math.round(100f / focusD)} cm" else "lontano"))
            return
        }
        when (bkStage) {
            0 -> shoot()
            4 -> bkAskSave()
            else -> {}
        }
    }

    private fun bkAskSave(exit: Boolean = false) {
        if (bkDlg?.isShowing == true) return
        bkDlg = AlertDialog.Builder(this, android.R.style.Theme_Material_Dialog_Alert)
            .setNegativeButton("Continua", null)
            .setMessage(if (exit) "Salvare la foto e uscire?" else "Salvare la foto? Resti nel ritocco.")
            .setPositiveButton("Salva") { _, _ -> bkSave(exit) }.show()
    }

    /** Icona in basso a destra: attiva/disattiva il filtro, oppure (ESC) chiede di uscire dalla regolazione. */
    private fun onBokehBtn() {
        when {
            bkStage == 6 -> bkInvia()
            bkStage == 3 || bkStage == 4 -> bkAskExit()
            bkStage != 0 -> {}
            !bkEngineOk -> toast("Filtro bokeh non disponibile: OpenCV non si è avviato")
            !manualFocus -> toast("Il filtro bokeh richiede il fuoco manuale")
            !macroOn -> toast("Attiva MACRO per usare il filtro bokeh")
            else -> {
                bokehOn = !bokehOn
                prefs.edit().putBoolean("bokeh", bokehOn).apply()
                bkRefreshIcons()
                toast(if (bokehOn) "Bokeh attivo: due scatti, il secondo alla distanza minima" else "Bokeh disattivato")
            }
        }
    }

    /** Aggiorna icona del filtro e aspetto del tasto di scatto in base allo stato. */
    private fun bkRefreshIcons() {
        runOnUiThread {
            if (!::bokehBtn.isInitialized || !::shutterV.isInitialized) return@runOnUiThread
            val avail = bkEngineOk && macroOn && manualFocus
            bokehBtn.setImageResource(when {
                bkStage >= 3 -> R.drawable.bokeh_esc
                bokehOn && avail -> R.drawable.bokeh_on
                else -> R.drawable.bokeh_off
            })
            bokehBtn.alpha = when {
                bkStage == 0 && !avail -> 0.4f
                bkStage == 1 || bkStage == 2 || bkStage == 5 -> 0.5f
                else -> 1f
            }
            shutterV.skin = when {
                bkStage == 4 || bkStage == 5 -> bkSaveBmp
                bokehOn && avail -> bkClic
                else -> null
            }
            shutterV.alpha = if (bkStage == 0 || bkStage == 4 || bkStage == 6) 1f else 0.5f
        }
    }

    private fun bkMsg(t: String) {
        runOnUiThread { promptV.visibility = View.GONE; bkMsgV.text = t; bkMsgV.visibility = View.VISIBLE }
    }

    // ---- scatti ----
    private fun bkStart1() {
        bkStage = 1
        bkAncore.clear(); bkAggiungiAncora()                 // il soggetto: riquadro e distanza del primo scatto
        bkHaveRes = false
        bkFocusBytes = null
        bkBgBytes = null
        bkTau = 2.0
        bkDefaultLevelParams()
        bkClearEdits()
        bkGen++
        bkMsg("Bokeh: primo scatto…")
        bkRefreshIcons()
    }

    /** Risultato del primo scatto: esposizione e bilanciamento da riusare identici nel secondo. */
    private fun bkStoreResult(res: TotalCaptureResult) {
        bkExpNs = res.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
        bkIsoV = res.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0
        bkGains = res.get(CaptureResult.COLOR_CORRECTION_GAINS)
        bkTrans = res.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)
        bkHaveRes = true
    }

    /** Secondo scatto: stessa esposizione e stesso bianco del primo, così le due foto si fondono senza scalini. */
    private fun bkApplyLocks(b: CaptureRequest.Builder) {
        if (manualOk && bkExpNs > 0L && bkIsoV > 0 && isoMax > 0 && expMax > 0L) {
            b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
            b.set(CaptureRequest.SENSOR_SENSITIVITY, bkIsoV.coerceIn(isoMin, isoMax))
            b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, bkExpNs.coerceIn(expMin, expMax))
        }
        val g = bkGains
        val t = bkTrans
        if (wbOk && g != null && t != null) {
            b.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_OFF)
            b.set(CaptureRequest.COLOR_CORRECTION_MODE, CameraMetadata.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX)
            b.set(CaptureRequest.COLOR_CORRECTION_GAINS, g)
            b.set(CaptureRequest.COLOR_CORRECTION_TRANSFORM, t)
        }
    }

    private fun bkStartSecond() {
        bkForceD = effMin            // distanza minima EFFETTIVA (con il moltiplicatore scelto nelle impostazioni)
        bkMsg("Bokeh: secondo scatto…")
        bkRefreshIcons()
        update()
        bg?.postDelayed({ bkWaitSecond(0) }, 200L)
    }

    private fun bkWaitSecond(n: Int) {
        if (bkStage != 2) return
        if ((lensMoving || !bkHaveRes) && n < 30) { bg?.postDelayed({ bkWaitSecond(n + 1) }, 80L); return }
        bg?.postDelayed({ if (bkStage == 2) fire(true) }, 250L)    // la lente ha finito di muoversi: piccola pausa e scatto
    }

    private fun bkShotFailed() {
        if (bkFocusBytes != null) {
            toast("Secondo scatto non riuscito: salvo la foto a fuoco")
            bkExitSaveFocus()
        } else {
            bkReset()
            busy = false
            endFlash()
            restoreZoom()
            toast("Scatto non riuscito")
        }
    }

    // ---- elaborazione ----
    private fun bkPrepare() {
        val f = bkFocusBytes
        val g = bkBgBytes
        if (f == null || g == null) { bkShotFailed(); return }
        bkStage = 3
        val gen = bkGen
        val ori = bkFocusOri
        bkForceD = 0f
        endFlash()
        restoreZoom()
        update()
        bkMsg("Elaborazione…")
        bkRefreshIcons()
        runOnUiThread { bkView.setImageDrawable(null); bkView.visibility = View.VISIBLE }
        bkExec.execute {
            val cover = makeBmp(f, ori, 4)     // intanto si vede la foto a fuoco, non l'anteprima sfocata
            ui.post { if (gen == bkGen && bkStage >= 3 && cover != null) bkSetBmp(cover) }
            ModelloProfondita.curva = prefs.getFloat("curva", 2.0f).toDouble()
            ModelloProfondita.filiEstesi = prefs.getBoolean("filiEstesi", false)
            ModelloProfondita.dettaglio = prefs.getBoolean("dettaglio", false)
            ModelloProfondita.sfondoUniforme = prefs.getBoolean("sfondoUniforme", false)
            ModelloProfondita.bordo = prefs.getInt("bordo", 2)
            ModelloProfondita.rientro = prefs.getInt("rientro", 0)
            val job = BokehJob(f, g)
            job.orientamento = ori
            job.ancore = bkAncore.toFloatArray()
            val ok = job.prepare()
            val reason = job.failReason
            ui.post {
                if (gen != bkGen || bkStage != 3) { bkExec.execute { job.release() }; return@post }
                if (!ok) {
                    bkExec.execute { job.release() }
                    toast("Bokeh non riuscito ($reason): salvo la foto a fuoco")
                    bkExitSaveFocus()
                    return@post
                }
                bkJob = job
                bkStage = 4
                bkSliderR.f = 0.3f; bkRingTol = 0.3f
                bkDefaultLevelParams()
                bkClearEdits()
                bkApplyPending()
                bkMsgV.visibility = View.GONE
                bkApplyEditUi()
                toast("${job.diag} · rete${if (ModelloProfondita.dettaglio) " con dettaglio" else ""}: ${String.format(Locale.US, "%.1f", ModelloProfondita.msRete / 1000.0)} s")
                bkRefreshIcons()
                bkRequestPreview()
            }
        }
    }

    // ---- ritocco a mano della maschera: gomma meno (cancella) e gomma più (aggiunge), con zoom a pizzico ----
    private fun bkClearEdits() { bkStrokes.clear(); bkRedo.clear(); bkOpen = 0; bkMode = 0; bkLevelsOpen = false; bkLive = null; bkShown = null; bkLast = null; bkCur = null; bkEraserMode = 0; bkZoom = 1f; bkTx = 0f; bkTy = 0f }

    private fun bkStrokesSnapshot(): List<FloatArray> {
        val l = ArrayList<FloatArray>(bkStrokes)          // i tratti conclusi non vengono più modificati
        bkCur?.let { if (it.size >= 3) l.add(it.toFloatArray()) }
        return l
    }

    private fun bkSetBmp(b: Bitmap) { bkView.setImageBitmap(b); bkApplyMatrix() }

    /** Adatta l'immagine alla vista, per lo zoom corrente. Se è più piccola della vista resta centrata, altrimenti non esce dai bordi. */
    private fun bkApplyMatrix() {
        val d = bkView.drawable ?: return
        val vw = bkView.width.toFloat(); val vh = bkView.height.toFloat()
        val dw = d.intrinsicWidth.toFloat(); val dh = d.intrinsicHeight.toFloat()
        if (vw <= 0f || vh <= 0f || dw <= 0f || dh <= 0f) return
        val sc = Math.min(vw / dw, vh / dh) * bkZoom
        val cw = dw * sc; val ch = dh * sc
        bkTx = if (cw > vw) bkTx.coerceIn(vw - cw, 0f) else (vw - cw) / 2f
        bkTy = if (ch > vh) bkTy.coerceIn(vh - ch, 0f) else (vh - ch) / 2f
        val m = Matrix(); m.setScale(sc, sc); m.postTranslate(bkTx, bkTy)
        bkView.imageMatrix = m
    }

    /** Ingrandisce o riduce tenendo ferma sotto le dita la parte di immagine che ci sta sotto. */
    private fun bkZoomBy(f: Float, fx: Float, fy: Float) {
        bkView.drawable ?: return
        val mv = FloatArray(9); bkView.imageMatrix.getValues(mv)
        val z1 = (bkZoom * f).coerceIn(1f, 6f)               // oltre ~6x non si guadagna precisione: la maschera ha una risoluzione finita
        val k = z1 / bkZoom
        bkZoom = z1
        bkTx = fx - (fx - mv[Matrix.MTRANS_X]) * k
        bkTy = fy - (fy - mv[Matrix.MTRANS_Y]) * k
        bkApplyMatrix()
    }

    private fun bkPanBy(dx: Float, dy: Float) { bkTx += dx; bkTy += dy; bkApplyMatrix() }

    /**
     * Raggio del pennello come frazione del lato lungo dell'immagine. Sullo schermo la misura è fissa: ingrandendo
     * l'immagine lo stesso pennello copre meno immagine, e si lavora sui dettagli più fini.
     */
    private fun bkBrushFrac(): Float = bkFracFromDp(when (bkBrushSize) { 0 -> 4f; 1 -> 10f; else -> 26f })

    /** Misura sullo schermo (dp) -> frazione del lato lungo dell'immagine, tenendo conto dello zoom di quel momento. */
    private fun bkFracFromDp(dp: Float): Float {
        val d = bkView.drawable ?: return 0.01f
        val m = FloatArray(9); bkView.imageMatrix.getValues(m)
        val lungo = max(d.intrinsicWidth, d.intrinsicHeight) * m[Matrix.MSCALE_X]
        if (lungo <= 0f) return 0.01f
        return (dpf(dp) / lungo).coerceIn(0.0004f, 0.2f)
    }

    /**
     * Modalità editor: il menu in alto sparisce e al suo posto compare la barra strumenti. Con una gomma attiva
     * i cursori si nascondono per liberare l'immagine. Fuori dall'editor l'immagine torna intera.
     */
    private fun bkApplyEditUi() {
        val on = bkStage == 4
        bkTopBox.visibility = if (on) View.INVISIBLE else View.VISIBLE
        bkEdBar.visibility = if (on) View.VISIBLE else View.GONE
        bkBox.visibility = if (on && !bkLevelsOpen) View.VISIBLE else View.GONE
        if (::bkSliderO.isInitialized) {
            bkSliderO.f = bkPhotoF; bkSliderOP.f = bkPhotoF
            bkSliderO.visibility = if (bkEraserMode == 7 || bkEraserMode == 3) View.VISIBLE else View.GONE    // O in basso dove si vede la maschera: Fili e Paint
            bkBox.post {                                    // il pannello cambia altezza: non deve uscire in alto
                if (bkBox.top > 0) bkBox.translationY = getSharedPreferences("bokeh_ui", MODE_PRIVATE)
                    .getFloat("cursoriY", 0f).coerceIn(-bkBox.top.toFloat(), 0f)
            }
        }
        fun look(t: TextView, active: Boolean, col: Int) = (t.background as GradientDrawable).setColor(if (active) col else 0xCC2C2C2E.toInt())
        for (t in listOf(bkMinusBtn, bkPlusBtn, bkSizeBtn)) t.visibility = if (bkLightMode) View.VISIBLE else View.GONE   // servono solo alle luci
        look(bkMinusBtn, bkEraserMode == 1, 0xE6C62828.toInt())     // rosso: toglie una luce
        look(bkPlusBtn, bkEraserMode == 2, 0xE62E7D32.toInt())      // verde: aggiunge una luce
        look(bkLightBtn, bkLightMode, 0xE62E7D32.toInt())
        look(bkAimBtn, bkAim, 0xE61565C0.toInt())
        bkAimRefresh()
        if (::bkLevelsBox.isInitialized) {
            bkLevelsBox.visibility = if (on && bkLevelsOpen && !bkOrigView) View.VISIBLE else View.GONE      // con ORIG premuto sparisce, poi riappare
            look(bkPaintBtn, bkEraserMode == 3, 0xE6EF6C00.toInt())
            look(bkFiliBtn, bkEraserMode == 7, 0xE62E7D32.toInt())
            look(bkCopiaBtn, bkEraserMode == 8, 0xE61565C0.toInt())
            look(bkAloneBtn, bkEraserMode == 9, 0xE66A1B9A.toInt())
        }
        bkPeekBtn.visibility = if (on) View.VISIBLE else View.GONE
        if (::bkSliderR.isInitialized) bkSliderR.visibility = if (bkRings && (bkEraserMode == 0 || bkLightMode)) View.VISIBLE else View.GONE
        bkPeekLook()
        bkTopArea.minimumHeight = if (on) dp(104) else 0              // spazio sufficiente per la riga di pulsanti
        bkSizeLook()
        if (!on) { bkZoom = 1f; bkTx = 0f; bkTy = 0f }
        bkApplyMatrix()
    }

    /** Valori di partenza di B e M per ogni livello. */
    private fun bkDefaultLevelParams() {
        val b = doubleArrayOf(0.58, 0.44, 0.0, 0.44, 0.58, 0.70, 0.81)
        for (i in 0..6) { bkLvB[i] = b[i]; bkLvM[i] = 0.0 }
        if (::bkSliderLB.isInitialized) bkLevelUi()
    }

    /** Progetto con un solo B e due M: si convertono in valori per livello, per vederlo simile a come era. */
    private fun bkLoadLevelParams(p: org.json.JSONObject) {
        bkDefaultLevelParams()
        val b = p.optJSONArray("lvB"); val m = p.optJSONArray("lvM")
        if (b != null && b.length() == 7 && m != null && m.length() == 7) {
            val curvaVecchia = p.optInt("v", 1) == 3             // fino alla versione 3 la sfocatura saliva come cursore^1,3: si converte per vederla uguale
            for (i in 0..6) { bkLvB[i] = b.getDouble(i); bkLvM[i] = m.getDouble(i) }
            if (curvaVecchia) for (i in 0..6) bkLvB[i] = Math.pow(bkLvB[i].coerceIn(0.0, 1.0), 1.3 / 2.2)
        } else {
            val sc = p.optDouble("b", 0.6) / 0.6
            for (i in 0..6) bkLvB[i] = (bkLvB[i] * sc).coerceIn(0.0, 1.0)
            bkLvM[2] = p.optDouble("edge", 0.0)
            val en = p.optDouble("edgeN", 0.0)
            for (i in 3..5) bkLvM[i] = en
        }
        bkLvB[2] = 0.0
        if (::bkSliderLB.isInitialized) bkLevelUi()
    }

    /** Allinea i cursori B e M della finestra Paint. */
    private fun bkLevelUi() {
        bkSliderLB.f = bkLvB[6].toFloat(); bkSliderLB.invalidate()
        bkSliderB.f = bkLvB[6].toFloat()
        bkSliderLM.f = bkLvM[2].toFloat(); bkSliderLM.invalidate()
    }

    /** Primo tocco: pennello grigio e sua finestra. Con la finestra aperta: spegne il pennello. */
    private fun bkPaintToggle() {
        if (bkStage != 4) return
        bkClosePreview()
        if (bkEraserMode == 3 && bkLevelsOpen) { bkEraserMode = 0; bkLevelsOpen = false }
        else { bkEraserMode = 3; bkLevelsOpen = true; bkLightMode = false; bkLevelUi() }
        bkApplyEditUi(); bkRequestPreview()
    }

    private var bkSwallow = false                     // il gesto che ha chiuso la finestra Levels non deve fare altro
    private var bkAim = false                         // Aim: il pollice muove il pennello a distanza; si scrive solo trascinando
    private lateinit var bkAimBtn: TextView
    private lateinit var bkAimView: AimView
    private var bkAimBx = Float.NaN                   // posizione del pennello sulla vista
    private var bkAimBy = Float.NaN
    private var bkAimTheta = -Math.PI.toFloat() / 2f  // direzione dal pollice al pennello (all'inizio il pennello sta sopra il pollice)
    private var bkAimMode = 0                         // 0 = nessun dito, 1 = pollice che muove il pennello, 2 = si ruota l'asse trascinando l'aggancio
    private var bkAimPid = -1
    private var bkAimOffX = 0f
    private var bkAimOffY = 0f
    private var bkAimStartX = 0f
    private var bkAimStartY = 0f

    /** Pennello (disco) con l'asse pollice–pennello–aggancio, sovrapposto all'immagine; non intercetta i tocchi. */
    private inner class AimView(ctx: android.content.Context) : View(ctx) {
        var on = false; var markers = false
        var bx = 0f; var by = 0f; var r = 0f
        var tx = 0f; var ty = 0f; var hx = 0f; var hy = 0f
        var col = Color.WHITE
        private val pRing = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
        private val pEdge = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = dpf(1f); color = Color.BLACK }
        private val pFill = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
        override fun onDraw(c: Canvas) {
            if (!on) return
            pRing.color = col; pFill.color = (col and 0x00FFFFFF) or 0x33000000
            if (markers) {
                pRing.strokeWidth = dpf(1.5f); c.drawLine(tx, ty, hx, hy, pRing)               // l'asse
                pRing.strokeWidth = dpf(2.5f)
                c.drawCircle(tx, ty, dpf(22f), pFill); c.drawCircle(tx, ty, dpf(22f), pRing)   // dove posare il pollice
                c.drawCircle(hx, hy, dpf(14f), pRing); c.drawCircle(hx, hy, dpf(3f), pFill)    // aggancio: trascinato ruota l'asse
                c.drawCircle(hx, hy, dpf(3f), pRing)
            }
            pRing.strokeWidth = dpf(2.5f)
            c.drawCircle(bx, by, r, pFill); c.drawCircle(bx, by, r, pRing)
            c.drawCircle(bx, by, Math.max(1f, r - dpf(1.5f)), pEdge)
            c.drawCircle(bx, by, dpf(1.5f), pRing)
        }
    }

    /** Raggio del pennello sullo schermo, in dp (per lo Smart è la sua fascia d'azione). */
    private fun bkBrushRadiusDp(): Float = if (bkEraserMode == 7) 14f else if (bkEraserMode == 3) bkPaintDp() else when (bkBrushSize) { 0 -> 4f; 1 -> 10f; else -> 26f }

    private fun bkAimDist(): Float = dpf(63)          // circa 1 cm sullo schermo

    private fun bkAimInit() {
        val w = bkView.width.toFloat(); val h = bkView.height.toFloat()
        if (bkAimBx.isNaN() || bkAimBy.isNaN()) { bkAimBx = w / 2f; bkAimBy = h / 2f }
        bkAimBx = bkAimBx.coerceIn(0f, w); bkAimBy = bkAimBy.coerceIn(0f, h)
    }

    /** Aggiorna il disegno del pennello e dell'asse: visibili con Aim acceso e uno strumento di maschera attivo. */
    private fun bkAimRefresh() {
        if (!::bkAimView.isInitialized) return
        val v = bkAimView
        val act = bkAim && bkStage == 4 && bkEraserMode != 0 && bkEraserMode != 8 && bkOpen == 0 && !bkOrigView && bkView.width > 0
        if (!act) { if (v.on) { v.on = false; v.invalidate() }; return }
        bkAimInit()
        val ux = Math.cos(bkAimTheta.toDouble()).toFloat(); val uy = Math.sin(bkAimTheta.toDouble()).toFloat()
        val d = bkAimDist()
        v.on = true; v.markers = bkAimMode != 1                        // con il pollice sul pennello spariscono pollice e aggancio
        v.bx = bkAimBx; v.by = bkAimBy; v.r = dpf(bkBrushRadiusDp())
        v.tx = bkAimBx - d * ux; v.ty = bkAimBy - d * uy               // pollice: dalla parte opposta all'aggancio
        v.hx = bkAimBx + d * ux; v.hy = bkAimBy + d * uy               // aggancio: simmetrico al pollice rispetto al pennello
        v.col = Color.rgb(64, 224, 255)
        v.invalidate()
    }

    /** Tocco con Aim: il pollice appoggia a ~1 cm dal pennello e lo muove; un tocco sull'aggancio ruota l'asse; si scrive solo trascinando. Un secondo dito interrompe il tratto e passa al pinch/pan. */
    private fun bkAimTouch(e: MotionEvent): Boolean {
        val ac = e.actionMasked
        val d = bkAimDist()
        if (ac == MotionEvent.ACTION_DOWN) {
            bkAimPid = e.getPointerId(0)
            bkMulti = false; bkMoved = false
            bkDownT = android.os.SystemClock.uptimeMillis()
            bkDownX = e.x; bkDownY = e.y
            bkAimInit()
            val ux = Math.cos(bkAimTheta.toDouble()).toFloat(); val uy = Math.sin(bkAimTheta.toDouble()).toFloat()
            if (Math.hypot((e.x - (bkAimBx + d * ux)).toDouble(), (e.y - (bkAimBy + d * uy)).toDouble()) < dpf(32)) {
                bkAimMode = 2                                          // si è preso l'aggancio: l'asse ruota intorno al pennello
            } else {
                bkAimMode = 1                                          // pollice: il pennello sta a una distanza d, lungo l'asse
                bkAimOffX = d * ux; bkAimOffY = d * uy
                bkAimBx = (e.x + bkAimOffX).coerceIn(0f, bkView.width.toFloat()); bkAimBy = (e.y + bkAimOffY).coerceIn(0f, bkView.height.toFloat())
                bkAimStartX = bkAimBx; bkAimStartY = bkAimBy
            }
            bkAimRefresh()
            return true
        }
        val i = e.findPointerIndex(bkAimPid)
        when (ac) {
            MotionEvent.ACTION_MOVE -> if (i >= 0) {
                val x = e.getX(i); val y = e.getY(i)
                if (bkAimMode == 2) {
                    if (Math.hypot((x - bkAimBx).toDouble(), (y - bkAimBy).toDouble()) > dpf(8)) bkAimTheta = Math.atan2((y - bkAimBy).toDouble(), (x - bkAimBx).toDouble()).toFloat()
                } else if (bkAimMode == 1) {
                    bkAimBx = (x + bkAimOffX).coerceIn(0f, bkView.width.toFloat()); bkAimBy = (y + bkAimOffY).coerceIn(0f, bkView.height.toFloat())
                    if (!bkMoved && Math.hypot((x - bkDownX).toDouble(), (y - bkDownY).toDouble()) > dpf(8)) {
                        bkMoved = true; bkStrokeAdd(bkAimStartX, bkAimStartY)      // il tratto parte dal punto in cui era stato posato il pennello
                    }
                    if (bkMoved) bkStrokeAdd(bkAimBx, bkAimBy)
                }
                bkAimRefresh()
            }
            MotionEvent.ACTION_POINTER_UP, MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                val mio = ac != MotionEvent.ACTION_POINTER_UP || e.getPointerId(e.actionIndex) == bkAimPid
                if (mio) {
                    if (bkAimMode == 1) {
                        if (bkMoved) bkStrokeEnd()
                    }
                    bkAimMode = 0; bkAimPid = -1
                    bkAimRefresh()
                }
            }
            else -> {}                                                 // POINTER_DOWN e simili: ignorati
        }
        return true
    }

    private fun bkHit(v: View, x: Int, y: Int): Boolean {
        if (v.visibility != View.VISIBLE) return false
        val a = IntArray(2); v.getLocationOnScreen(a)
        return android.graphics.Rect(a[0], a[1], a[0] + v.width, a[1] + v.height).contains(x, y)
    }

    /** Un tocco fuori dalla finestra Paint la fa sparire; se cadeva sull'immagine serve solo a questo (niente tratto con la gomma). */
    override fun dispatchTouchEvent(ev: MotionEvent): Boolean {
        if (bkSwallow) {
            if (ev.actionMasked == MotionEvent.ACTION_UP || ev.actionMasked == MotionEvent.ACTION_CANCEL) bkSwallow = false
            return true
        }
        if (ev.actionMasked == MotionEvent.ACTION_DOWN && bkLevelsOpen && ::bkLevelsBox.isInitialized && bkLevelsBox.visibility == View.VISIBLE) {
            val x = ev.rawX.toInt(); val y = ev.rawY.toInt()
            if (!bkHit(bkLevelsBox, x, y) && !bkHit(bkPaintBtn, x, y) && !bkHit(bkPeekBtn, x, y)) {     // Preview e ORIG non la chiudono
                bkLevelsOpen = false; bkApplyEditUi()
                if (::bkView.isInitialized && bkHit(bkView, x, y) && !bkHit(bkPeekBtn, x, y) && !bkHit(bkBox, x, y)) { bkSwallow = true; return true }
            }
        }
        return super.dispatchTouchEvent(ev)
    }

    /** Pulsante a due righe: segno grande sopra, scritta piccola sotto. */
    private fun bkSym(t: TextView, mark: String, label: String = "Light") {
        val sp = android.text.SpannableString("$mark\n$label")
        sp.setSpan(android.text.style.RelativeSizeSpan(2.1f), 0, mark.length, android.text.Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        sp.setSpan(android.text.style.RelativeSizeSpan(0.62f), mark.length + 1, sp.length, android.text.Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        t.maxLines = 2; t.setLineSpacing(0f, 0.85f); t.text = sp
    }

    private fun bkSizeLook() = bkSym(bkSizeBtn, "SML".substring(bkBrushSize, bkBrushSize + 1), "Brush")

    private fun bkPeekLook() {
        bkAimRefresh()
        bkModeBtns.forEachIndexed { i, b ->
            (b.background as GradientDrawable).setColor(if (bkOpen == i + 1) 0xE6EF6C00.toInt() else 0xCC2C2C2E.toInt())
        }
        (bkRingBtn.background as GradientDrawable).setColor(if (bkRings) 0xE62E7D32.toInt() else 0xCC2C2C2E.toInt())
    }

    private fun bkTogglePreview(n: Int) {
        if (bkStage != 4) return
        if (bkOpen == n) bkClosePreview()
        else { bkOpen = n; bkMode = n; bkPeekLook(); bkRequestPreview() }
    }

    /** Chiude l'anteprima e torna alle sagome (senza ricalcolare nulla). */
    private val bkRefreshRun = Runnable { if (bkOpen != 0 || bkLightMode) bkRequestPreview() }
    /** B e simili: se l'anteprima è aperta si ricalcola dopo una breve pausa, senza chiuderla. */
    private fun bkRefreshSoon() { ui.removeCallbacks(bkRefreshRun); ui.postDelayed(bkRefreshRun, 450) }

    private fun bkClosePreview() {
        if (bkOpen == 0) return
        bkOpen = 0
        bkShown?.let { bkSetBmp(it) }
        bkPeekLook()
    }

    /** Selettore a due stati: toccare lo stato attivo lo spegne. */
    private fun bkSetEraser(mode: Int) {
        if (bkStage != 4) return
        bkClosePreview()
        bkEraserMode = if (bkEraserMode == mode) 0 else mode
        bkLevelsOpen = false
        bkRequestPreview()
                bkApplyEditUi()
    }
    private fun bkToggleSize() { if (bkStage != 4) return; bkBrushSize = (bkBrushSize + 1) % 3; bkApplyEditUi() }
    /** Avanti/indietro: sposta un ritocco da una pila all'altra e mostra la coppia a cui appartiene. */
    private fun bkStep(from: ArrayList<FloatArray>, to: ArrayList<FloatArray>) {
        if (bkStage != 4 || from.isEmpty()) return
        bkClosePreview()
        val st = from.removeAt(from.size - 1); to.add(st)
        val code = st[0].toInt()
        if (code in 410..411) bkLightMode = true
        else bkLightMode = false
        bkApplyEditUi()
        bkRequestPreview()
    }


    // ---- progetti: due foto, ritocchi e impostazioni in un file, per riprendere il lavoro più tardi ----
    private fun bkProjectDir(): java.io.File = java.io.File(getExternalFilesDir(null), "progetti").also { it.mkdirs() }

    private fun bkSaveProject() {
        if (bkStage != 4) return
        val f = bkFocusBytes; val g = bkBgBytes
        if (f == null || g == null) { toast("Progetto non salvabile"); return }
        bkWriteProject(f, g, bkFocusOri, bkStrokes.toList())
        bkSave()                                  // con il progetto si salvano anche la foto a fuoco e quella sfocata
    }

    /** Scrive il progetto (le due foto, le impostazioni e i ritocchi) nell'app e, se possibile, anche in Download/MacroCamera. */
    private fun bkWriteProject(f: ByteArray, g: ByteArray, ori: Int, strokes: List<FloatArray>) {
        val meta = org.json.JSONObject().apply {
            put("v", 7); put("ori", ori); put("tau", bkTau); put("lvB", org.json.JSONArray(bkLvB.toList())); put("lvM", org.json.JSONArray(bkLvM.toList())); put("mode", bkMode)
            put("rings", bkRings); put("ringTol", bkRingTol.toDouble()); put("ancore", org.json.JSONArray().also { a -> for (v in bkAncore) a.put(v.toDouble()) })
            put("strokes", org.json.JSONArray().apply { strokes.forEach { st -> put(org.json.JSONArray().apply { st.forEach { put(it.toDouble()) } }) } })
        }
        toast("Saving project…")
        Thread {
            try {
                val name = "bokeh_" + java.text.SimpleDateFormat("yyyyMMdd_HHmmss", java.util.Locale.US).format(java.util.Date()) + ".bkp"
                val pf = java.io.File(bkProjectDir(), name)
                java.util.zip.ZipOutputStream(pf.outputStream().buffered()).use { z ->
                    z.putNextEntry(java.util.zip.ZipEntry("meta.json")); z.write(meta.toString().toByteArray()); z.closeEntry()
                    z.putNextEntry(java.util.zip.ZipEntry("focus.jpg")); z.write(f); z.closeEntry()
                    z.putNextEntry(java.util.zip.ZipEntry("bg.jpg")); z.write(g); z.closeEntry()
                }
                val shared = bkShareProjectCopy(pf)
                ui.post { toast(if (shared) "Project saved: $name (copy in Download/MacroCamera)" else "Project saved: $name") }
            } catch (e: Exception) { ui.post { toast("Progetto non salvato: ${e.message}") } }
        }.start()
    }

    /** Dopo il secondo scatto il progetto si salva subito, senza elaborare le foto, e l'app è pronta per un altro scatto: si elabora aprendo il progetto. */
    private fun bkAutoSaveShot() {
        val f = bkFocusBytes; val g = bkBgBytes
        if (f == null || g == null) { bkShotFailed(); return }
        val ori = bkFocusOri
        endFlash(); restoreZoom()
        bkWriteProject(f, g, ori, emptyList())
        bkSalvaFoto(f, g, ori)
        bkReset()
        busy = false
    }

    /** Dopo lo scatto, in sottofondo: salva in galleria la foto a fuoco e quella con lo sfondo sfocato. */
    private fun bkSalvaFoto(f: ByteArray, g: ByteArray, ori: Int) {
        val tau = bkTau; val lvB = bkLvB.clone(); val lvM = bkLvM.clone()
        val rings = bkRings; val ringSens = 32.0 - 24.0 * bkRingTol
        val ancore = bkAncore.toFloatArray()
        toast("Preparo le due foto…")
        bkExec.execute {
            val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            val uriF = try { saveJpeg(f, "MACRO_$stamp.jpg") } catch (e: Exception) { null }
            var out: ByteArray? = null
            var reason: String? = null
            try {
                ModelloProfondita.curva = prefs.getFloat("curva", 2.0f).toDouble()
                ModelloProfondita.filiEstesi = prefs.getBoolean("filiEstesi", false)
                ModelloProfondita.dettaglio = prefs.getBoolean("dettaglio", false)
                ModelloProfondita.sfondoUniforme = prefs.getBoolean("sfondoUniforme", false)
                ModelloProfondita.bordo = prefs.getInt("bordo", 2)
                ModelloProfondita.rientro = prefs.getInt("rientro", 0)
                val job = BokehJob(f, g)
                job.orientamento = ori
                job.ancore = ancore
                try {
                    if (job.prepare()) out = job.renderFinal(tau, lvB, lvM, emptyList(), rings, ringSens)
                    if (out == null) reason = "${job.failReason}"
                } finally { job.release() }
            } catch (t: Throwable) { reason = t.message ?: t.javaClass.simpleName }
            val img = out
            val uriB = if (img != null) try { saveJpeg(img, "MACRO_${stamp}_bokeh.jpg") } catch (e: Exception) { null } else null
            val last = uriB ?: uriF
            val th = makeThumb(img ?: f, ori)
            runOnUiThread {
                if (last != null) { lastUri = last; if (th != null) thumbV.setImageBitmap(th) }
                toast(if (uriB != null && uriF != null) "Salvate: foto a fuoco e sfocata" else "Foto sfocata non salvata: ${reason ?: "errore di scrittura"}")
            }
        }
    }

    /** Copia pubblica del progetto in Download/MacroCamera: resiste alla disinstallazione, così dopo una nuova installazione si riapre senza rifare la foto. */
    private fun bkShareProjectCopy(file: java.io.File): Boolean {
        if (android.os.Build.VERSION.SDK_INT < 29) return false
        return try {
            val cv = android.content.ContentValues().apply {
                put(android.provider.MediaStore.MediaColumns.DISPLAY_NAME, file.name)
                put(android.provider.MediaStore.MediaColumns.MIME_TYPE, "application/octet-stream")
                put(android.provider.MediaStore.MediaColumns.RELATIVE_PATH, "Download/MacroCamera")
            }
            val uri = contentResolver.insert(android.provider.MediaStore.Downloads.EXTERNAL_CONTENT_URI, cv) ?: return false
            val o = contentResolver.openOutputStream(uri) ?: return false
            o.use { out -> file.inputStream().use { it.copyTo(out) } }
            true
        } catch (e: Exception) { false }
    }

    /** Tasto Project: salvare il progetto o aprirne un altro. */
    private fun bkProjectMenu() {
        if (bkStage != 4) return
        if (bkDlg?.isShowing == true) return
        bkDlg = AlertDialog.Builder(this, android.R.style.Theme_Material_Dialog_Alert)
            .setItems(arrayOf("Save project", "Open project")) { _, i -> if (i == 0) bkSaveProject() else bkProjectOpenWindow() }
            .setNegativeButton("Cancel", null).show()
    }

    /** Miniatura della foto a fuoco di un progetto, con una copia in cache per aprire la finestra in fretta. */
    private fun bkProjectThumb(file: java.io.File): Bitmap? {
        val dir = java.io.File(cacheDir, "prjthumb").also { it.mkdirs() }
        val tf = java.io.File(dir, file.name + "_" + file.lastModified() + ".jpg")
        if (tf.exists()) return BitmapFactory.decodeFile(tf.path)
        var ori = 0
        var fb: ByteArray? = null
        try {
            java.util.zip.ZipInputStream(file.inputStream().buffered()).use { z ->
                var e = z.nextEntry
                while (e != null && fb == null) {
                    when (e.name) {
                        "meta.json" -> ori = org.json.JSONObject(String(z.readBytes())).optInt("ori", 0)
                        "focus.jpg" -> fb = z.readBytes()
                    }
                    e = z.nextEntry
                }
            }
        } catch (e: Exception) { return null }
        val b = fb ?: return null
        val bm = makeThumb(b, ori) ?: return null
        try { tf.outputStream().use { bm.compress(Bitmap.CompressFormat.JPEG, 80, it) } } catch (e: Exception) { }
        return bm
    }

    /** Finestra Open project: solo le miniature della foto a fuoco; Browse files apre un progetto da un'altra cartella (es. Download). */
    private fun bkProjectOpenWindow(): Boolean {
        if ((bkStage != 0 && bkStage != 4) || (bkStage == 0 && busy)) { toast("Finish the current operation first"); return true }
        val files = bkProjectDir().listFiles { f -> f.name.endsWith(".bkp") }?.sortedByDescending { it.lastModified() } ?: emptyList()
        val grid = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(8), dp(8), dp(8), dp(8)) }
        val scroll = android.widget.ScrollView(this).apply { addView(grid) }
        val ex = java.util.concurrent.Executors.newSingleThreadExecutor()
        var dlg: AlertDialog? = null
        var row: LinearLayout? = null
        files.forEachIndexed { idx, f ->
            if (idx % 3 == 0) { row = LinearLayout(this); grid.addView(row) }
            val iv = android.widget.ImageView(this).apply {
                scaleType = android.widget.ImageView.ScaleType.CENTER_CROP
                setBackgroundColor(0xFF2C2C2E.toInt())
                setOnClickListener { dlg?.dismiss(); bkOpenProject { f.inputStream() } }
            }
            row?.addView(iv, LinearLayout.LayoutParams(dp(96), dp(96)).apply { setMargins(dp(3), dp(3), dp(3), dp(3)) })
            ex.execute { val bm = bkProjectThumb(f); if (bm != null) runOnUiThread { iv.setImageBitmap(bm) } }
        }
        if (files.isEmpty()) grid.addView(TextView(this).apply {
            text = "No saved projects in the app.\nUse Browse files to open one, for example from Download/MacroCamera."
            setTextColor(Color.WHITE); setPadding(dp(8), dp(16), dp(8), dp(16))
        })
        dlg = AlertDialog.Builder(this, android.R.style.Theme_Material_Dialog_Alert).setTitle("Open project").setView(scroll)
            .setNeutralButton("Browse files…") { _, _ -> bkBrowseProject() }
            .setNegativeButton("Cancel", null).show()
        dlg.setOnDismissListener { ex.shutdownNow() }
        return true
    }

    /** Sceglie un file .bkp da qualunque cartella: serve dopo una nuova installazione, quando i progetti dell'app sono spariti. */
    @Suppress("DEPRECATION")
    private fun bkBrowseProject() {
        val i = Intent(Intent.ACTION_OPEN_DOCUMENT).apply { addCategory(Intent.CATEGORY_OPENABLE); type = "*/*" }
        try { startActivityForResult(i, 8) } catch (e: Exception) { toast("No file browser available") }
    }

    /** Apre un progetto; dal ritocco, se ci sono modifiche non salvate, chiede conferma. */
    private fun bkOpenProject(src: () -> java.io.InputStream) {
        if (bkStage == 4) {
            val dirty = bkStrokes.isNotEmpty() && (bkSavedSig == null || bkSavedSig != bkSig())
            val go = { bkReset(); busy = false; bkLoadProject(src) }
            if (!dirty) go()
            else AlertDialog.Builder(this, android.R.style.Theme_Material_Dialog_Alert)
                .setMessage("Discard the current edits and open the project?")
                .setPositiveButton("Open") { _, _ -> go() }.setNegativeButton("Cancel", null).show()
        } else bkLoadProject(src)
    }

    private fun bkLoadProject(src: () -> java.io.InputStream) {
        busy = true
        toast("Opening project…")
        Thread {
            try {
                var meta: org.json.JSONObject? = null; var fb: ByteArray? = null; var gb: ByteArray? = null
                java.util.zip.ZipInputStream(src().buffered()).use { z ->
                    var e = z.nextEntry
                    while (e != null) {
                        when (e.name) { "meta.json" -> meta = org.json.JSONObject(String(z.readBytes())); "focus.jpg" -> fb = z.readBytes(); "bg.jpg" -> gb = z.readBytes() }
                        e = z.nextEntry
                    }
                }
                val m = meta; val f = fb; val g = gb
                if (m == null || f == null || g == null) throw Exception("file incompleto")
                ui.post {
                    bkFocusBytes = f; bkBgBytes = g; bkFocusOri = m.optInt("ori", 0); bkPending = m
                    bkHaveRes = false; bkGen++; bkStage = 2; bkPrepare()
                }
            } catch (e: Exception) { ui.post { busy = false; toast("Progetto non aperto: ${e.message}") } }
        }.start()
    }

    /** Dopo l'elaborazione, rimette impostazioni e ritocchi del progetto aperto. */
    private fun bkApplyPending() {
        val p = bkPending ?: return
        bkPending = null
        try {
            bkTau = p.optDouble("tau", bkTau)
            bkLoadLevelParams(p)
            bkMode = p.optInt("mode", 0); bkRings = p.optBoolean("rings", false)
            bkRingTol = p.optDouble("ringTol", 0.3).toFloat(); bkSliderR.f = bkRingTol
            bkAncore.clear(); p.optJSONArray("ancore")?.let { a -> for (i in 0 until a.length()) bkAncore.add(a.optDouble(i).toFloat()) }
            val arr = p.optJSONArray("strokes")
            val vecchio = p.optInt("v", 1) < 7                  // dalla versione 6 ci sono due livelli e la profondità dipinta: i vecchi ritocchi non sono compatibili
            var scartati = 0
            for (i in 0 until (arr?.length() ?: 0)) {
                val a = arr!!.getJSONArray(i)
                val st = FloatArray(a.length()) { a.getDouble(it).toFloat() }
                if (vecchio && st[0].toInt() !in 410..411) scartati++ else bkStrokes.add(st)       // restano solo le luci
            }
            if (scartati > 0) toast("Project from an older version: the level retouches were skipped (they work differently now)")
        } catch (e: Exception) { toast("Progetto: alcune impostazioni non lette") }
    }



    /** Punto dello schermo -> coordinate normalizzate 0..1 della maschera (orientamento del sensore), null se fuori dall'immagine. */
    private fun bkViewToMask(x: Float, y: Float): FloatArray? {
        val d = bkView.drawable ?: return null
        val inv = Matrix()
        if (!bkView.imageMatrix.invert(inv)) return null
        val p = floatArrayOf(x, y)
        inv.mapPoints(p)
        val ur = p[0] / d.intrinsicWidth; val vr = p[1] / d.intrinsicHeight
        if (ur < 0f || ur > 1f || vr < 0f || vr > 1f) return null
        return when (((bkFocusOri % 360) + 360) % 360) {      // inverso di rotateBmp(bmp, bkFocusOri)
            90 -> floatArrayOf(vr, 1f - ur)
            180 -> floatArrayOf(1f - ur, 1f - vr)
            270 -> floatArrayOf(1f - vr, ur)
            else -> floatArrayOf(ur, vr)
        }
    }

    /** Aggiunge un punto al tratto in corso (lo crea al primo punto: il segno del raggio dice se cancella (+) o aggiunge (-)). */
    private fun bkStrokeAdd(x: Float, y: Float) {
        val p = bkViewToMask(x, y) ?: return
        var cur = bkCur
        if (cur == null) {
            cur = ArrayList()
            if (bkLightMode) cur.add(if (bkEraserMode == 2) 411f else 410f)      // luci: + ne aggiunge una, − toglie quelle sotto il pennello
            else if (bkEraserMode == 3) { cur.add(502f); cur.add(bkFracFromDp(bkPaintDp())); cur.add(bkGreyF); cur.add(bkSoftF) }
            else if (bkEraserMode == 7) { cur.add(900f); cur.add(bkFracFromDp(14f)) }   // fascia entro cui si cerca il filo
            else if (bkEraserMode == 9) { cur.add(904f); cur.add(bkFracFromDp(14f)) }   // fascia da ripulire
            else return
            bkCur = cur
        }
        val n = cur.size
        if (n >= 3 && Math.abs(cur[n - 2] - p[0]) < 0.0005f && Math.abs(cur[n - 1] - p[1]) < 0.0005f) return
        cur.add(p[0]); cur.add(p[1])
        bkLiveDraw(p)
    }

    private fun bkStrokeEnd() {
        val c = bkCur ?: return
        val paint = c[0] == 502f
        if (c.size >= (if (paint) 4 else 2) + (if (c[0] == 900f) 4 else 2)) { bkStrokes.add(c.toFloatArray()); bkRedo.clear() }
        bkCur = null
        bkLast = null
        bkPeekLook()
        if (bkStale || paint || c[0] == 900f || c[0] == 904f || bkLightMode) { bkStale = false; bkRequestPreview() }
    }

    /** Disegna il segmento direttamente a video: nessun calcolo del motore. */
    private fun bkLiveDraw(p: FloatArray) {
        if (bkLightMode || bkEraserMode == 7) {       // luci e Fili: si vede la traccia
            val foto = bkLive?.get(0) ?: return
            val out = bkShown ?: return
            val x = p[0] * foto.width; val y = p[1] * foto.height
            val a = bkLast ?: floatArrayOf(x, y)
            val cv = Canvas(out); cv.setMatrix(bkRot)
            cv.drawLine(a[0], a[1], x, y, Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.YELLOW; strokeWidth = Math.max(2f, foto.width / 300f); strokeCap = Paint.Cap.ROUND
            })
            bkLast = floatArrayOf(x, y)
            bkView.invalidate()
            return
        }
        if (bkEraserMode == 3) {                      // pennello grigio: si disegna sulla mappa di profondità
            val l = bkLive ?: return
            val g = l[1] ?: return
            val c = bkCur ?: return
            val x = p[0] * g.width; val y = p[1] * g.height
            val r = Math.max(1f, c[1] * Math.max(g.width, g.height))
            val a = bkLast ?: floatArrayOf(x, y)
            val tono = (c[2] * 255).toInt()
            val pen = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.rgb(tono, tono, tono); strokeWidth = 2 * r; strokeCap = Paint.Cap.ROUND
                if (c[3] > 0.02f) maskFilter = android.graphics.BlurMaskFilter(r * c[3] * 0.6f, android.graphics.BlurMaskFilter.Blur.NORMAL)
            }
            val box = RectF(Math.min(a[0], x), Math.min(a[1], y), Math.max(a[0], x), Math.max(a[1], y)).apply { inset(-2 * r - 5, -2 * r - 5) }
            val cv = Canvas(g)
            cv.saveLayer(box, null)
            cv.drawLine(a[0], a[1], x, y, pen)
            cv.restore()
            bkLast = floatArrayOf(x, y)
            bkCompose(box); bkView.invalidate()
            return
        }
    }



    /** Foto + velature, solo nel rettangolo cambiato (coordinate del sensore, ruotate da bkRot). */
    private fun bkCompose(dirty: RectF?) {
        val l = bkLive ?: return
        val out = bkShown ?: return
        val cv = Canvas(out)
        cv.setMatrix(bkRot)
        if (dirty != null) cv.clipRect(dirty)
        fun velo(col: Int) = Paint().apply { colorFilter = PorterDuffColorFilter(col, PorterDuff.Mode.SRC_IN) }
        l[0]?.let { cv.drawBitmap(it, 0f, 0f, null) }
        if (bkOrigView) return
        val guidaSopra = Paint().apply { alpha = (bkPhotoF * 255).toInt() }
        if ((bkEraserMode == 3 || bkEraserMode == 7) && !bkLightMode) l[1]?.let { g ->        // pennello: mappa in bianco e nero con la foto guida sopra
            cv.drawBitmap(g, 0f, 0f, null)
            l[0]?.let { cv.drawBitmap(it, 0f, 0f, guidaSopra) }
        }
        if (bkLightMode) bkLights?.let { c ->            // maschera delle luci: macchie verdi sopra la foto a fuoco
            val pf = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL; color = Color.argb(95, 60, 220, 90) }
            val ps = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 3f; color = Color.argb(230, 60, 220, 90) }
            var i = 0
            while (i + 2 < c.size) { cv.drawCircle(c[i], c[i + 1], c[i + 2], pf); cv.drawCircle(c[i], c[i + 1], c[i + 2], ps); i += 3 }
        }
    }

    /** Tasto ORIG: finché è premuto si vede la foto a fuoco, senza maschere. */
    private fun bkShowOrig(on: Boolean) {
        if (bkStage != 4) return
        bkOrigView = on
        bkApplyEditUi()
        val shown = bkShown ?: return
        bkCompose(null)
        if (on || bkOpen == 0) bkSetBmp(shown) else bkPrevBmp?.let { bkSetBmp(it) }
        bkView.invalidate()
    }

    private fun bkShowLayers(l: Array<Bitmap?>, deg: Int) {
        val foto = l[0] ?: return
        bkLive = l
        bkRot.reset(); bkRot.postRotate(deg.toFloat())
        val box = RectF(0f, 0f, foto.width.toFloat(), foto.height.toFloat()); bkRot.mapRect(box)
        bkRot.postTranslate(-box.left, -box.top)
        val out = Bitmap.createBitmap(Math.round(box.width()), Math.round(box.height()), Bitmap.Config.ARGB_8888)
        bkShown = out
        bkCompose(null)
        bkSetBmp(out)
    }

    private fun bkFocus(e: MotionEvent): FloatArray {
        var sx = 0f; var sy = 0f
        for (i in 0 until e.pointerCount) { sx += e.getX(i); sy += e.getY(i) }
        return floatArrayOf(sx / e.pointerCount, sy / e.pointerCount)
    }

    /**
     * Un dito: con una gomma attiva disegna (un tocco senza trascinare fa un colpetto), altrimenti, se l'immagine è
     * ingrandita, la sposta. Due dita: pizzico per ingrandire/ridurre e spostamento; non si disegna mai.
     */
    private fun bkTouch(e: MotionEvent): Boolean {
        if (bkEraserMode == 7 && bkOpen != 0 && e.actionMasked == MotionEvent.ACTION_DOWN) bkClosePreview()   // con Fili un dito disegna sempre
        if (bkStage != 4) return false
        val aimAttivo = bkAim && bkEraserMode != 0 && bkEraserMode != 8 && bkOpen == 0
        bkScaleDet.onTouchEvent(e)                                                    // il pinch funziona sempre, anche con Aim
        if (aimAttivo && e.actionMasked != MotionEvent.ACTION_POINTER_DOWN && (e.actionMasked == MotionEvent.ACTION_DOWN || !bkMulti)) return bkAimTouch(e)    // Aim: il pollice muove il pennello a distanza
        if (aimAttivo && e.actionMasked == MotionEvent.ACTION_POINTER_DOWN) { bkAimMode = 0; bkAimPid = -1; bkAimRefresh() }       // un secondo dito: da qui in poi pinch e pan
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                bkMulti = false; bkMoved = false
                bkDownT = android.os.SystemClock.uptimeMillis()
                bkDownX = e.x; bkDownY = e.y; bkLastX = e.x; bkLastY = e.y
            }
            MotionEvent.ACTION_POINTER_DOWN -> {
                bkMulti = true
                bkLazoVia()                                              // due dita: il contorno si annulla
                if ((bkEraserMode == 7 || bkEraserMode == 9) && bkCur != null) { bkCur = null; bkLast = null; bkRequestPreview() }     // due dita: il giro si annulla
                bkStrokeEnd()                                        // se c'era un tratto in corso, lo chiude
                val c = bkFocus(e); bkLastX = c[0]; bkLastY = c[1]
            }
            MotionEvent.ACTION_MOVE -> {
                if (e.pointerCount >= 2) {
                    val c = bkFocus(e); bkPanBy(c[0] - bkLastX, c[1] - bkLastY); bkLastX = c[0]; bkLastY = c[1]
                } else if (bkMulti && bkEraserMode != 7) {                                // dopo un pizzico, il dito rimasto sposta l'immagine
                    bkPanBy(e.x - bkLastX, e.y - bkLastY); bkLastX = e.x; bkLastY = e.y
                } else if (bkEraserMode == 8) {                                            // Copia: trascinando si sposta, non si scrive
                    if (Math.hypot((e.x - bkDownX).toDouble(), (e.y - bkDownY).toDouble()) > dpf(6)) bkMoved = true
                    if (bkMoved) bkLazoPunto(e.x, e.y)                  // un dito traccia il contorno, due spostano
                } else if (bkEraserMode != 0 && (bkOpen == 0 || bkEraserMode == 9)) {   // Alone si usa sull'anteprima
                    if (!bkMoved && Math.hypot((e.x - bkDownX).toDouble(), (e.y - bkDownY).toDouble()) > dpf(3)) {
                        bkMoved = true; bkStrokeAdd(bkDownX, bkDownY)
                    }
                    if (bkMoved) bkStrokeAdd(e.x, e.y)
                } else if (bkZoom > 1.01f) {
                    bkPanBy(e.x - bkLastX, e.y - bkLastY); bkLastX = e.x; bkLastY = e.y
                }
            }
            MotionEvent.ACTION_POINTER_UP -> {
                val i = if (e.actionIndex == 0) 1 else 0
                if (i < e.pointerCount) { bkLastX = e.getX(i); bkLastY = e.getY(i) }
            }
            MotionEvent.ACTION_UP -> {
                if (!bkMulti && bkMoved && bkEraserMode == 8) bkLazoFine()
                else if (!bkMulti && !bkMoved && bkEraserMode == 8) bkCopiaTocco(e.x, e.y)
                else if (!bkMulti && bkEraserMode != 0 && bkEraserMode != 8 && (bkOpen == 0 || bkEraserMode == 9)) {
                    if (!bkMoved) bkStrokeAdd(bkDownX, bkDownY)      // tocco senza trascinare: un colpetto
                    bkStrokeEnd()
                }
            }
            MotionEvent.ACTION_CANCEL -> { bkLazoVia(); bkStrokeEnd() }
        }
        return true
    }

    /** Contorno a mano di Copia: si aggiunge un punto e si aggiorna la traccia gialla. */
    private fun bkLazoPunto(x: Float, y: Float) {
        if (bkCopiaDa == null) return
        if (bkLazoPath.isEmpty) {
            bkViewToMask(bkDownX, bkDownY)?.let { bkLazo.add(it[0]); bkLazo.add(it[1]) }
            bkLazoPath.moveTo(bkDownX, bkDownY)
            bkView.overlay.add(bkLazoDisegno)
        }
        bkViewToMask(x, y)?.let { bkLazo.add(it[0]); bkLazo.add(it[1]) }
        bkLazoPath.lineTo(x, y)
        bkLazoDisegno.setBounds(0, 0, bkView.width, bkView.height)
        bkView.invalidate()
    }

    private fun bkLazoVia() {
        bkLazo.clear(); bkLazoPath.reset()
        bkView.overlay.remove(bkLazoDisegno); bkView.invalidate()
    }

    /** Dito alzato: il contorno si chiude da solo e l'area prende la sfocatura di origine. */
    private fun bkLazoFine() {
        val da = bkCopiaDa
        if (da == null) { toast("Prima tocca un punto dello sfondo sfocato bene"); return }
        if (bkLazo.size >= 6) {
            bkStrokes.add(floatArrayOf(905f, da[0], da[1]) + bkLazo.toFloatArray()); bkRedo.clear()
            bkRequestPreview()
        }
        bkLazoVia()
    }

    /** Contagocce: il primo tocco sceglie la sfocatura buona, i successivi la copiano dove si tocca. */
    private fun bkCopiaTocco(x: Float, y: Float) {
        val p = bkViewToMask(x, y) ?: return
        val da = bkCopiaDa
        if (da == null) { bkCopiaDa = floatArrayOf(p[0], p[1]); toast("Ora tocca dove la sfocatura è sbagliata"); return }
        bkStrokes.add(floatArrayOf(903f, da[0], da[1], p[0], p[1])); bkRedo.clear()
        bkRequestPreview()
    }

    /** Anteprima ridotta: si accodano le richieste e si elabora sempre solo l'ultima posizione dei cursori. */
    private fun bkRequestPreview() {
        val job = bkJob ?: return
        if (bkStage != 4) return
        if (bkPrevBusy) { bkPrevAgain = true; return }
        bkPrevBusy = true
        ui.postDelayed(bkSpinShow, 250)
        val gen = bkGen
        val tau = bkTau
        val lvB = bkLvB.clone()
        val lvM = bkLvM.clone()
        val st = bkStrokesSnapshot()
        val peek = bkOpen
        val rings = bkRings
        val ringSens = 32.0 - 24.0 * bkRingTol
        val lightsMode = bkLightMode
        val filo = bkEraserMode == 7 && !lightsMode
        val ori = bkFocusOri
        bkExec.execute {
            var bmp: Bitmap? = null
            var l: Array<Bitmap?>? = null
            try {
                if (peek != 0) bmp = job.preview(tau, lvB, lvM, st, rings, ringSens)?.let { rotateBmp(it, ori) }
                else {
                    l = job.layers(st, lightsMode, ringSens)
                    // con Fili si lavora sul risultato sfocato, con la foto guida (cursore O) sopra
                    if (filo) job.preview(tau, lvB, lvM, st, rings, ringSens)?.let { p -> l?.set(1, p) }
                }
            } catch (t: Throwable) {
                android.util.Log.e("Bokeh", "errore anteprima", t)
                ui.post { toast("Anteprima: ${t.javaClass.simpleName} ${t.message ?: ""}") }
            }
            ui.post {
                bkPrevBusy = false
                ui.removeCallbacks(bkSpinShow)
                bkSpin.visibility = View.GONE
                if (gen == bkGen && bkStage == 4) {
                    val img = bmp
                    val strati = l
                    if (img != null && peek == bkOpen) {
                        bkPrevBmp = img; bkSetBmp(img)
                        if (rings && job.ringCount >= 0 && job.ringCount != bkRingToastN) { bkRingToastN = job.ringCount; toast("Luci rilevate: ${job.ringCount}") }
                    }
                    if (job.fillNote.isNotEmpty()) { toast(job.fillNote); job.fillNote = "" }
                    if (strati != null) {
                        if (bkCur != null) bkStale = true                   // si sta disegnando: si aggiorna a tratto finito
                        else if (bkStrokesSnapshot() != st) bkPrevAgain = true
                        else { bkLights = if (lightsMode) job.lastCircles else null; bkShowLayers(strati, ori) }
                    }
                }
                if (bkPrevAgain) { bkPrevAgain = false; bkRequestPreview() }
            }
        }
    }

    // ---- salvataggio e uscita ----
    /** "Impronta" dello stato di lavoro: serve a sapere se ci sono modifiche non ancora salvate. */
    private fun bkSig(): Int = listOf(bkStrokes.size, bkStrokes.sumOf { it.contentHashCode() }, bkTau, bkLvB.toList(), bkLvM.toList(), bkRings, bkRingTol).hashCode()

    private fun bkSave(exitAfter: Boolean = false) {
        if (bkStage != 4) return
        val job = bkJob ?: return
        val f = bkFocusBytes ?: return
        val ori = bkFocusOri
        val tau = bkTau
        val lvB = bkLvB.clone()
        val lvM = bkLvM.clone()
        val st = bkStrokesSnapshot()
        val kept = bkFocusUri
        val rings = bkRings
        val ringSens = 32.0 - 24.0 * bkRingTol
        val sig = bkSig()
        bkStage = 5
        bkApplyEditUi()
        bkMsg("Salvataggio…")
        bkRefreshIcons()
        bkExec.execute {
            val out = job.renderFinal(tau, lvB, lvM, st, rings, ringSens)
            val reason = job.failReason
            val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            val uriF = kept ?: try { saveJpeg(f, "MACRO_$stamp.jpg") } catch (e: Exception) { null }
            val uriB = if (out != null) try { saveJpeg(out, "MACRO_${stamp}_bokeh.jpg") } catch (e: Exception) { null } else null
            val th = makeThumb(if (uriB != null && out != null) out else f, ori)
            runOnUiThread {
                if (uriF != null) bkFocusUri = uriF
                val last = uriB ?: uriF
                if (last != null) {
                    lastUri = last
                    if (th != null) thumbV.setImageBitmap(th)
                    promptTxt.text = if (uriB == null) "Bokeh non riuscito: salvata la foto a fuoco" else if (kept == null) "Foto salvata (originale + bokeh)" else "Variante bokeh salvata"
                    promptV.visibility = View.VISIBLE
                    ui.removeCallbacks(hidePrompt)
                    ui.postDelayed(hidePrompt, 7000)
                } else toast("Salvataggio non riuscito")
                if (out == null) toast("Bokeh non riuscito: $reason")
                if (exitAfter && last != null) { bkReset(); busy = false }
                else {                                   // si resta nel ritocco: si può modificare e salvare ancora
                    if (last != null) bkSavedSig = sig
                    bkStage = 4
                    bkMsgV.visibility = View.GONE
                    bkApplyEditUi()
                    bkRefreshIcons()
                }
            }
        }
    }

    /** Riporta tutto allo stato normale (macro pronta a un nuovo scatto). Non salva nulla. */
    private fun bkReset() {
        bkGen++
        bkStage = 0
        bkForceD = 0f
        bkFocusBytes = null
        bkBgBytes = null
        bkFocusUri = null
        bkSavedSig = null
        runOnUiThread {
            ui.removeCallbacks(bkSpinShow); if (::bkSpin.isInitialized) bkSpin.visibility = View.GONE
            bkPrevBmp = null; bkOrigView = false; bkLastTapT = 0L; bkRingToastN = -2; bkLightMode = false; bkLights = null
            val j = bkJob
            bkJob = null
            if (j != null) bkExec.execute { j.release() }
            bkPrevBusy = false
            bkPrevAgain = false
            if (::bkView.isInitialized) {
                bkView.setImageDrawable(null)
                bkView.visibility = View.GONE
                bkBox.visibility = View.GONE
                if (::bkLevelsBox.isInitialized) bkLevelsBox.visibility = View.GONE
                bkEdBar.visibility = View.GONE
                bkTopBox.visibility = View.VISIBLE
                bkMsgV.visibility = View.GONE
            }
            bkRefreshIcons()
        }
        update()
    }

    /** Uscita senza il bokeh: viene salvata SOLO la foto scattata a fuoco. */
    private fun bkExitSaveFocus() {
        val f = bkFocusBytes
        val ori = bkFocusOri
        val kept = bkFocusUri != null
        bkReset()
        endFlash()
        restoreZoom()
        if (f != null && !kept) Thread { finishSave(f, ori) }.start() else busy = false
    }

    private fun bkAskExit() {
        if (bkStage != 3 && bkStage != 4) return
        if (bkDlg?.isShowing == true) return
        val d = AlertDialog.Builder(this, android.R.style.Theme_Material_Dialog_Alert)
        val dirty = bkSavedSig == null || bkSavedSig != bkSig()
        if (bkStage == 4 && dirty) {
            d.setMessage("Uscire dal ritocco? Ci sono modifiche non salvate.")
                .setPositiveButton("Salva ed esci") { _, _ -> ui.post { bkSave(true) } }
                .setNeutralButton("Esci") { _, _ -> if (bkStage == 3 || bkStage == 4) bkExitSaveFocus() }
        } else {
            d.setMessage(if (bkStage == 4) "Uscire dal ritocco?" else "Sicuro di voler uscire senza salvare? Verrà salvata solo la foto scattata a fuoco.")
                .setPositiveButton("Esci") { _, _ -> if (bkStage == 3 || bkStage == 4) bkExitSaveFocus() }
        }
        bkDlg = d.setNegativeButton("Resta", null).show()
    }

    /** Se l'app va in secondo piano durante la procedura non si perde la foto a fuoco. */
    private fun bkOnPause() {
        if (bkStage == 0) return
        bkDlg?.dismiss()
        if (bkStage == 6) { bkInvia(); return }
        if (bkStage == 5) return                      // il salvataggio finisce da solo
        if (bkStage == 3 || bkStage == 4) {           // il lavoro resta aperto; la foto a fuoco va comunque in salvo
            val f = bkFocusBytes
            if (f != null && bkFocusUri == null) bkFocusUri = try { saveJpeg(f) } catch (e: Exception) { null }
            return
        }
        if (bkFocusBytes != null) bkExitSaveFocus() else { bkReset(); busy = false }
    }

    private fun makeBmp(b: ByteArray, deg: Int, sample: Int): Bitmap? = try {
        val o = BitmapFactory.Options().apply { inSampleSize = sample }
        val bm = BitmapFactory.decodeByteArray(b, 0, b.size, o)
        rotateBmp(bm, deg)
    } catch (e: Throwable) {
        null
    }

    private fun rotateBmp(bm: Bitmap, deg: Int): Bitmap {
        if (deg % 360 == 0) return bm
        val m = Matrix().apply { postRotate(deg.toFloat()) }
        val r = Bitmap.createBitmap(bm, 0, 0, bm.width, bm.height, m, true)
        if (r != bm) bm.recycle()
        return r
    }

    /** Durante la procedura il tasto indietro fa la stessa cosa del tasto ESC invece di chiudere l'app. */
    @Suppress("OVERRIDE_DEPRECATION")
    override fun onBackPressed() {
        when {
            bkStage == 6 -> bkInvia()
            bkStage == 3 || bkStage == 4 -> bkAskExit()
            bkStage != 0 -> {}
            else -> super.onBackPressed()
        }
    }

    private fun openPhoto(u: Uri) {
        val i = Intent(Intent.ACTION_VIEW).setDataAndType(u, "image/jpeg")
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        try {
            startActivity(Intent(i).setPackage("com.google.android.apps.photos"))
        } catch (e: Exception) {
            try { startActivity(i) } catch (e2: Exception) { toast("Nessuna app per aprire la foto") }
        }
    }

    // =====================================================================
    // Scatto vocale
    // =====================================================================
    private fun refreshVoiceDiag() {
        val t = voiceDiagTv ?: return
        val sb = StringBuilder(focusLine()).append("\n").append(zoomLine()).append("\n").append(flashLine())
        if (vmode == 2) {
            val lvl = ((nLevel / max(1f, nThr)) * 10f).roundToInt().coerceIn(0, 10)
            sb.append("\nRumore: ").append("█".repeat(lvl)).append("░".repeat(10 - lvl)).append("  (pieno = scatta)")
            sb.append("\nSoglia ").append(nThr.toInt()).append(" · fondo ").append(nBase.toInt()).append(" · scatti ").append(nHits)
        }
        t.text = sb.toString()
    }

    private fun setVmode(m: Int) {
        stopMic()
        vmode = m
        prefs.edit().putInt("vmode", m).apply()
        startMic()
        if (dlg?.isShowing == true) settingsBox?.let { fillSettings(it) }
    }

    private fun startMic() {
        if (vmode == 2) startNoise()
    }

    private fun stopMic() {
        stopNoise()
    }

    @SuppressLint("MissingPermission")
    private fun startNoise() {
        if (!noiseOn || noiseRun) return
        if (!has(Manifest.permission.RECORD_AUDIO)) {
            askRuntime(arrayOf(Manifest.permission.RECORD_AUDIO), 2)
            return
        }
        val rate = 16000
        val minBuf = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val r = try {
            AudioRecord(MediaRecorder.AudioSource.MIC, rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, max(minBuf, 4096) * 2)
        } catch (e: Exception) { null }
        if (minBuf <= 0 || r == null || r.state != AudioRecord.STATE_INITIALIZED) {
            try { r?.release() } catch (e: Exception) {}
            toast("Microfono non disponibile")
            setVmode(0)
            return
        }
        rec = r
        noiseRun = true
        r.startRecording()
        noiseThread = Thread {
            val buf = ShortArray(rate / 50)
            var base = 0f
            var warm = 0
            var cool = 0L
            while (noiseRun) {
                val n = r.read(buf, 0, buf.size)
                if (n <= 0) continue
                var sum = 0.0
                for (i in 0 until n) { val v = buf[i].toDouble(); sum += v * v }
                val rms = sqrt(sum / n).toFloat()
                nLevel = rms
                if (warm < 25) {
                    base = if (warm == 0) rms else base * 0.9f + rms * 0.1f
                    warm++
                    nBase = base
                    continue
                }
                val k = when (nSens) { 0 -> 8f; 2 -> 3.5f; else -> 5f }
                val floor = when (nSens) { 0 -> 3000f; 2 -> 1000f; else -> 1800f }
                val thr = max(base * k, floor)
                nThr = thr
                val now = System.currentTimeMillis()
                if (rms > thr && now > cool) {
                    cool = now + 2500
                    nHits++
                    ui.post { shoot() }
                } else if (rms <= thr) {
                    base = base * 0.98f + rms * 0.02f
                }
                nBase = base
            }
        }.also { it.start() }
        toast("Scatto a rumore attivo: pronuncia un suono netto")
    }

    private fun stopNoise() {
        noiseRun = false
        try { rec?.stop() } catch (e: Exception) {}
        try { noiseThread?.join(300) } catch (e: Exception) {}
        noiseThread = null
        try { rec?.release() } catch (e: Exception) {}
        rec = null
    }

    // =====================================================================
    // Impostazioni
    // =====================================================================
    private fun showSettings() {
        val box = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(20), dp(16), dp(20), dp(8)) }
        settingsBox = box
        fillSettings(box)
        dlg = AlertDialog.Builder(this, android.R.style.Theme_Material_Dialog_Alert)
            .setView(ScrollView(this).apply { addView(box) })
            .setPositiveButton("Chiudi", null)
            .create()
        dlg!!.setOnDismissListener { ui.removeCallbacks(diagTick) }
        dlg!!.show()
        ui.removeCallbacks(diagTick)
        ui.post(diagTick)
    }

    private fun fillSettings(box: LinearLayout) {
        box.removeAllViews()
        fun label(t: String) = TextView(this).apply {
            text = t; setTextColor(0xFF9A9AA0.toInt()); textSize = 12f; setPadding(0, dp(14), 0, dp(4))
        }
        fun btn(t: String, on: Boolean, f: () -> Unit) = Button(this).apply {
            text = t; isAllCaps = false
            setTextColor(if (on) Color.BLACK else Color.WHITE)
            setBackgroundColor(if (on) GREEN else 0xFF3A3A3E.toInt())
            setOnClickListener { f() }
        }
        fun row(vararg v: View) = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            for (x in v) addView(x, LinearLayout.LayoutParams(0, WC, 1f).apply { marginEnd = dp(6) })
        }

        box.addView(TextView(this).apply { text = "Impostazioni"; textSize = 18f; setTextColor(Color.WHITE); typeface = Typeface.DEFAULT_BOLD })

        box.addView(label("SALVA LE FOTO IN"))
        val tree = prefs.getString("tree", null)
        val folder = if (tree == null) "DCIM/Macro (predefinita)" else
            try { DocumentsContract.getTreeDocumentId(Uri.parse(tree)).substringAfter(':').ifEmpty { "(radice)" } } catch (e: Exception) { "cartella scelta" }
        box.addView(TextView(this).apply { text = folder; setTextColor(Color.WHITE); textSize = 15f })
        box.addView(row(
            btn("Scegli cartella…", false) { pickFolder() },
            btn("Predefinita", tree == null) { prefs.edit().remove("tree").apply(); fillSettings(box) }
        ))

        if (manualFocus) {
            box.addView(label("DISTANZA MINIMA DI FUOCO (× QUELLA DICHIARATA DAL TELEFONO)"))
            val base = if (minFocus > 1f) 100f / minFocus else 0f
            val names = arrayOf("1.0×", "0.7×", "0.55×")
            fun mb(i: Int) = btn(names[i] + (if (base > 0f) "\n" + fmtCm(base * MULS[i], false) + " cm" else ""), minMul == MULS[i]) { setMinMul(i) }
            box.addView(row(mb(0), mb(1), mb(2)))
            box.addView(TextView(this).apply {
                text = "Alcuni telefoni (es. Galaxy S9) vanno oltre il valore dichiarato, altri lo limitano: controlla la riga «Fuoco»."
                setTextColor(0xFF9A9AA0.toInt()); textSize = 11f; setPadding(0, dp(4), 0, 0)
            })
        }

        if (flashOk) {
            box.addView(label("FLASH: METODO"))
            fun fm(v: Int, t: String) = btn(t, flashMode == v) {
                flashMode = v
                prefs.edit().putInt("flashmode", v).apply()
                fillSettings(box)
            }
            box.addView(row(fm(0, "Flash vero\n(impulso del LED)"), fm(1, "Torcia\n(luce continua)")))
            box.addView(TextView(this).apply {
                text = "Flash vero: la potenza la decide il telefono con un pre-lampo di misura. Torcia: il LED resta acceso circa un secondo intorno allo scatto e l'esposizione si adatta da sola (più affidabile, meno potente). Con ISO manuale si usa sempre la torcia."
                setTextColor(0xFF9A9AA0.toInt()); textSize = 11f; setPadding(0, dp(4), 0, 0)
            })
            box.addView(label("FLASH: LUMINOSITÀ DELLA FOTO"))
            fun fb(v: Int) = btn(if (v == 0) "0 (telefono)" else String.format(Locale.US, "%+d EV", v), flashAdj.toInt() == v) {
                flashAdj = v.toFloat()
                prefs.edit().putInt("flashadj", v).apply()
                update()
                fillSettings(box)
            }
            box.addView(row(fb(-2), fb(-1), fb(0)))
            box.addView(row(fb(1), fb(2)))
            box.addView(TextView(this).apply {
                text = "La potenza del LED la decide il telefono e da qui non si può cambiare (Camera2 lo permette solo su Android 15 o più recente). Questa voce regola invece quanta luce registra il sensore: −1 EV dimezza la luminosità della foto, +1 la raddoppia. Il telefono può limitare la correzione (di solito a ±2 EV)."
                setTextColor(0xFF9A9AA0.toInt()); textSize = 11f; setPadding(0, dp(4), 0, 0)
            })
        }

        box.addView(label("BOKEH: CURVA DELLA MAPPA (PIÙ ALTA = CIÒ CHE È VICINO AL FUOCO SFUMA MENO)"))
        val curva = prefs.getFloat("curva", 2.0f)
        fun cambia(passo: Float) {
            val v = Math.round((curva + passo).coerceIn(1f, 5f) * 10f) / 10f
            prefs.edit().putFloat("curva", v).apply()
            fillSettings(box)
        }
        box.addView(row(
            btn("−", false) { cambia(-0.2f) },
            btn(String.format(Locale.US, "%.1f", curva), true) { cambia(2.0f - curva) },
            btn("+", false) { cambia(0.2f) }
        ))
        box.addView(TextView(this).apply {
            text = "1.0 = scala lineare, come in origine. Tocca il valore per tornare a 2.0. Vale dalla prossima foto o riaprendo un progetto."
            setTextColor(0xFF9A9AA0.toInt()); textSize = 11f; setPadding(0, dp(4), 0, 0)
        })

        box.addView(label("BOKEH: RECUPERO AUTOMATICO DEI FILI"))
        val estesi = prefs.getBoolean("filiEstesi", false)
        fun setFili(v: Boolean) { prefs.edit().putBoolean("filiEstesi", v).apply(); fillSettings(box) }
        box.addView(row(
            btn("Normale\n(solo chiari, brevi)", !estesi) { setFili(false) },
            btn("Esteso\n(anche scuri, lunghi)", estesi) { setFili(true) }
        ))

        box.addView(label("BOKEH: DETTAGLIO SUL SOGGETTO (PIÙ LENTO)"))
        val dettaglio = prefs.getBoolean("dettaglio", false)
        fun setDettaglio(v: Boolean) { prefs.edit().putBoolean("dettaglio", v).apply(); fillSettings(box) }
        box.addView(row(
            btn("No", !dettaglio) { setDettaglio(false) },
            btn("Sì", dettaglio) { setDettaglio(true) }
        ))

        box.addView(label("BOKEH: SFONDO UNIFORME"))
        val uniforme = prefs.getBoolean("sfondoUniforme", false)
        fun setUniforme(v: Boolean) { prefs.edit().putBoolean("sfondoUniforme", v).apply(); fillSettings(box) }
        box.addView(row(
            btn("No\n(sfumatura graduale)", !uniforme) { setUniforme(false) },
            btn("Sì\n(sfondo lontano)", uniforme) { setUniforme(true) }
        ))

        box.addView(label("BOKEH: FOTO ORIGINALE ATTORNO AI SOGGETTI DAVANTI"))
        val bordo = prefs.getInt("bordo", 2)
        fun setBordo(v: Int) { prefs.edit().putInt("bordo", v).apply(); fillSettings(box) }
        box.addView(row(
            btn("Largo", bordo == 2) { setBordo(2) },
            btn("Stretto", bordo == 1) { setBordo(1) },
            btn("No", bordo == 0) { setBordo(0) }
        ))

        box.addView(label("BOKEH: RIENTRO DEL BORDO (SOLO CORPI PIENI)"))
        val rientro = prefs.getInt("rientro", 0)
        fun setRientro(v: Int) { prefs.edit().putInt("rientro", v.coerceIn(0, 12)).apply(); fillSettings(box) }
        box.addView(row(
            btn("−", false) { setRientro(rientro - 1) },
            btn("$rientro", true) { setRientro(0) },
            btn("+", false) { setRientro(rientro + 1) }
        ))
        box.addView(TextView(this).apply {
            text = "0 = come prima. Sopra lo 0 il bordo rientra nel soggetto e la foto originale attorno non viene rimessa. Tocca il numero per azzerare. Vale riaprendo un progetto."
            setTextColor(0xFF9A9AA0.toInt()); textSize = 11f; setPadding(0, dp(4), 0, 0)
        })

        box.addView(label("ANTEPRIMA"))
        fun setFit(c: Boolean) {
            coverFit = c
            prefs.edit().putInt("fit", if (c) 1 else 0).apply()
            applyFit()
            fillSettings(box)
        }
        box.addView(row(
            btn("Mostra intera\n(con bande)", !coverFit) { setFit(false) },
            btn("Adatta alla finestra\n(taglia i bordi)", coverFit) { setFit(true) }
        ))

        box.addView(label("SCATTO A RUMORE VOCALE"))
        box.addView(row(
            btn("Spento", vmode == 0) { setVmode(0) },
            btn("Rumore vocale", vmode == 2) { setVmode(2) }
        ))
        if (vmode == 2) {
            box.addView(label("SENSIBILITÀ (PIÙ ALTA = SCATTA CON SUONI PIÙ DEBOLI)"))
            box.addView(row(
                btn("Bassa", nSens == 0) { nSens = 0; prefs.edit().putInt("nsens", 0).apply(); fillSettings(box) },
                btn("Media", nSens == 1) { nSens = 1; prefs.edit().putInt("nsens", 1).apply(); fillSettings(box) },
                btn("Alta", nSens == 2) { nSens = 2; prefs.edit().putInt("nsens", 2).apply(); fillSettings(box) }
            ))
        }

        box.addView(label("DIAGNOSTICA"))
        box.addView(TextView(this).apply {
            text = if (diag.isEmpty()) "Fotocamera non ancora aperta" else diag
            setTextColor(0xFFCCCCCC.toInt()); textSize = 12f
        })
        voiceDiagTv = TextView(this).apply {
            setTextColor(0xFFCCCCCC.toInt()); textSize = 12f; setPadding(0, dp(8), 0, 0)
        }
        box.addView(voiceDiagTv)
        refreshVoiceDiag()

        box.addView(TextView(this).apply {
            val vn = try { packageManager.getPackageInfo(packageName, 0).versionName } catch (e: Exception) { "?" }
            text = "Macrocamera by Pino Settino\nversione " + vn + " · " + BUILD_TAG
            setTextColor(0xFF8A8A90.toInt()); textSize = 12f; gravity = Gravity.CENTER
            setPadding(0, dp(18), 0, dp(6))
        }, LinearLayout.LayoutParams(MP, WC))
    }

    private fun pickFolder() {
        val i = Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).addFlags(
            Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION or
                Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION or Intent.FLAG_GRANT_PREFIX_URI_PERMISSION
        )
        @Suppress("DEPRECATION")
        startActivityForResult(i, 7)
    }

    @Suppress("DEPRECATION")
    override fun onActivityResult(rc: Int, res: Int, d: Intent?) {
        super.onActivityResult(rc, res, d)
        if (rc == 8) {                                           // Browse files: progetto scelto da una cartella qualsiasi
            val pu = d?.data
            if (res == RESULT_OK && pu != null) bkOpenProject { contentResolver.openInputStream(pu)!! }
            return
        }
        if (rc != 7 || res != RESULT_OK) return
        val u = d?.data ?: return
        try {
            contentResolver.takePersistableUriPermission(
                u, Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION
            )
        } catch (e: Exception) {
        }
        prefs.edit().putString("tree", u.toString()).apply()
        if (dlg?.isShowing == true) settingsBox?.let { fillSettings(it) }
    }
}
