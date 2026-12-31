package it.macrocam

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.Rect
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/*
 * Filtro bokeh: porting in Kotlin/OpenCV di registra.py, mappa_fuoco.py e composizione.py.
 *
 * Uso dall'Activity (SEMPRE su un thread di lavoro, mai sul thread della fotocamera né su quello UI):
 *   BokehEngine.init()                          una volta, in onCreate
 *   val job = BokehJob(jpegFuoco, jpegSfondo)
 *   job.prepare()                               dopo i due scatti: registrazione + mappe (parte lenta)
 *   job.preview(tau, b)                         ad ogni movimento dei cursori -> Bitmap (NON ruotata)
 *   job.renderFinal(tau, b)                     dopo OK -> JPEG a piena risoluzione, con EXIF copiato
 *   job.release()                               sempre, anche se si annulla
 *
 * Cinque livelli di sfocatura annidati (1 dentro lo sfondo, ognuno dentro il precedente). La seconda foto serve solo
 * all'allineamento: la sfocatura è calcolata dalla foto a fuoco.
 * Ritocchi: [±livello, raggio, u0, v0, ...] (+ aggiunge a quel livello, - toglie da quello e dai superiori);
 * [100 + livello] = RIEMPI (copia il livello inferiore).
 *
 * tau: tolleranza T (valore reale, consigliato 0.5..3.5, default 2.0)
 * lvB: cursore B di ognuno dei 7 livelli (-2..4), da 0 a 1 (0 = nessuna sfocatura; 1 = B_MAX_FRAC del lato lungo, risposta dolce all'inizio, che cresce verso la fine)
 * lvM: cursore M di ogni livello (morbidezza del suo bordo verso il livello dietro)
 *
 * Tutte le dimensioni "in pixel" sono ricondotte a frazioni del lato lungo (LAVORO = 1000, LOW = 504,
 * pari ai valori che nel codice Python valevano per una foto da 2016 px), quindi anteprima e finale si somigliano.
 */

private const val LAVORO = 1000.0       // lato lungo di lavoro per mappa di sfocatura e alpha
// Anelli (bokeh dei punti luce), come in bokeh_blur.py: luci cercate nel secondo scatto e dischi presi da lì, riportati al raggio R = r2 * sigma / sigma_ottica.
// Le luci sono una maschera modificabile: tratti 410 (toglie le luci toccate) e 411 (aggiunge una luce).
private const val RING_SENS = 15.0       // soglia di Hough: più bassa = più cerchi (30 ne perdeva uno su tre nelle foto di prova)
private const val RING_USE_BLOBS = false // rilevatore a macchie chiare: trova anche le luci minuscole ma dà falsi positivi (riflessi sul legno)
private const val RING_MIN_ATT = 0.0    // la luce di un disco molto ingrandito non scende sotto questa frazione
private const val RING_EXP = 1.5         // luminosità ∝ k^-1.5 (k = R / r), come nello script
private const val RING_SHARPEN = 0.6
private const val RING_GAIN = 1.0         // moltiplicatore globale della luce dei dischi
private const val RING_HIGHLIGHT = 1.0   // quanto riespandere i nuclei saturi prima dell'attenuazione (1 = nessuna)
private const val SNAP_TOL = 28.0        // pennello intelligente: distanza di colore (Lab, scala 8 bit) oltre la quale un pixel è "altro"
private const val RING_BLOB_THR = 28.0   // rilevatore a macchie: quanto deve superare lo sfondo locale (scala 8 bit)
private const val RING_MAX = 300         // numero massimo di cerchi usati
private const val RING_OVER = 0.0        // quota del disco che passa anche sopra il soggetto: 0 = tagliato dalla sagoma, 1 = sempre sovrapposto

private const val LOW = 504.0           // lato lungo delle mappe a bassa risoluzione (in Python: k=0.25 su 2016 px)
private const val EDGE0_MAX = 8.0       // M0=1 -> sfumatura del contorno del soggetto: sigma 1 + 8 px a risoluzione LAVORO (~0.8% del lato lungo)
private const val EDGE_N_K = 2.0        // Mn=1 -> sigma del confine tra due livelli = 2 x la differenza di sigma dei due livelli (risposta quadratica)
private const val STROKE_SOFT = 2.0     // sfumatura minima applicata al momento del tratto (antialias); la sfumatura vera si aggiunge dopo
private const val B_MAX_FRAC = 0.06     // B=1 -> sfocatura gaussiana aggiuntiva del 6% del lato lungo (121 px su 2016 px)
private const val B_CURVE = 2.2         // risposta del cursore B: sfocatura = B_MAX_FRAC * cursore^B_CURVE (poca all'inizio, cresce verso la fine)

private const val NB = 4                // livelli dietro il fuoco (1..4); davanti ce ne sono 2 (-2 e -1)

object BokehEngine {
    fun init(): Boolean = try { OpenCVLoader.initLocal() } catch (t: Throwable) { false }
}

// ---------------------------------------------------------------------------------------------
// Gestione memoria: i Mat vivono nella memoria nativa e il GC non li libera in tempo (a 32 bit si va
// in errore subito). Ogni Mat temporaneo si crea con mat() dentro scoped{} e viene rilasciato all'uscita.
// ---------------------------------------------------------------------------------------------
private class Scope {
    private val l = ArrayList<Mat>()
    fun mat(): Mat = Mat().also { l.add(it) }
    fun <M : Mat> track(m: M): M { l.add(m); return m }
    fun close() { for (m in l) m.release(); l.clear() }
}

private inline fun <R> scoped(f: Scope.() -> R): R {
    val s = Scope()
    try { return s.f() } finally { s.close() }
}

private fun blur(src: Mat, dst: Mat, sigma: Double) =
    Imgproc.GaussianBlur(src, dst, Size(0.0, 0.0), sigma)

/** Come blur(), ma per sigma grandi lavora su una copia ridotta (le maschere sono lisce): costo quasi costante. */
private fun blurWide(src: Mat, dst: Mat, sigma: Double) {
    if (sigma < 0.3) { src.copyTo(dst); return }
    if (sigma <= 6.0) { blur(src, dst, sigma); return }
    scoped {
        val f = 3.0 / sigma
        val sm = mat(); Imgproc.resize(src, sm, Size(), f, f, Imgproc.INTER_AREA)
        val bl = mat(); blur(sm, bl, sigma * f)
        Imgproc.resize(bl, dst, src.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
    }
}

/** Estende i valori noti nella zona ignota (known = 1 dove il valore è noto): stime a scale via via più strette, la più stretta vince dove è affidabile. */
private fun fillMulti(src: Mat, known: Mat, scales: DoubleArray): Mat {
    val out = Mat()
    scoped {
        val cur = mat(); src.copyTo(cur)
        val num0 = mat(); Core.multiply(src, known, num0)
        for (sc in scales) {
            val den = mat(); blurWide(known, den, sc)
            val num = mat(); blurWide(num0, num, sc)
            val dd = mat(); Core.add(den, Scalar(1e-4), dd)
            val est = mat(); Core.divide(num, dd, est)
            val conf = mat(); den.convertTo(conf, CvType.CV_32F, 3.0, 0.0); clip(conf, 0.0, 1.0)
            val diff = mat(); Core.subtract(est, cur, diff); Core.multiply(diff, conf, diff); Core.add(cur, diff, cur)
        }
        val unk = mat(); known.convertTo(unk, CvType.CV_32F, -1.0, 1.0)
        val kn = mat(); Core.multiply(src, known, kn)
        val cu = mat(); Core.multiply(cur, unk, cu)
        Core.add(kn, cu, out)
    }
    return out
}

private fun clip(m: Mat, lo: Double, hi: Double) {
    Core.max(m, Scalar(lo), m)
    Core.min(m, Scalar(hi), m)
}

private fun medianMasked(m: Mat, mask: Mat): Double {
    val n = m.total().toInt()
    val a = FloatArray(n); m.get(0, 0, a)
    val mk = ByteArray(n); mask.get(0, 0, mk)
    val l = FloatArray(n); var c = 0
    for (i in 0 until n) if (mk[i].toInt() != 0) l[c++] = a[i]
    if (c == 0) return 1.0
    java.util.Arrays.sort(l, 0, c)
    return l[c / 2].toDouble()
}

private fun percentilePos(m: Mat, p: Double): Double {
    val n = m.total().toInt()
    val a = FloatArray(n); m.get(0, 0, a)
    var c = 0
    for (v in a) if (v > 0f) c++
    if (c == 0) return 0.0
    val l = FloatArray(c); var j = 0
    for (v in a) if (v > 0f) l[j++] = v
    l.sort()
    return l[((c - 1) * p).toInt()].toDouble()
}

/** Campiona una banda (x0,y0,bw,bh) di un'immagine ideale larga wt×ht a partire da src (di qualsiasi risoluzione), bilineare. */
private fun sampleBand(src: Mat, wt: Int, ht: Int, x0: Int, y0: Int, bw: Int, bh: Int, dst: Mat) {
    val sx = src.cols().toDouble() / wt
    val sy = src.rows().toDouble() / ht
    val m = Mat(2, 3, CvType.CV_64F)
    m.put(0, 0, sx, 0.0, (x0 + 0.5) * sx - 0.5, 0.0, sy, (y0 + 0.5) * sy - 0.5)
    Imgproc.warpAffine(src, dst, m, Size(bw.toDouble(), bh.toDouble()),
        Imgproc.INTER_LINEAR or Imgproc.WARP_INVERSE_MAP, Core.BORDER_REPLICATE, Scalar(0.0))
    m.release()
}

/** Trasforma una banda con la similitudine sfondo->fuoco wm = [a b tx c d ty]. tScale riporta la traslazione alla risoluzione di src. */
private fun warpBand(src: Mat, wm: DoubleArray, tScale: Double, x0: Int, y0: Int, bw: Int, bh: Int, dst: Mat, interp: Int) {
    val m = Mat(2, 3, CvType.CV_64F)
    m.put(0, 0,
        wm[0], wm[1], wm[2] * tScale + wm[0] * x0 + wm[1] * y0,
        wm[3], wm[4], wm[5] * tScale + wm[3] * x0 + wm[4] * y0)
    Imgproc.warpAffine(src, dst, m, Size(bw.toDouble(), bh.toDouble()),
        interp or Imgproc.WARP_INVERSE_MAP, Core.BORDER_REPLICATE, Scalar(0.0))
    m.release()
}

// ---------------------------------------------------------------------------------------------
// Registrazione (registra.py)
// ---------------------------------------------------------------------------------------------
private fun prepReg(img: Mat, sc: Double, sigma: Double): Mat {
    val out = Mat()
    scoped {
        val g = mat(); Imgproc.cvtColor(img, g, Imgproc.COLOR_BGR2GRAY)
        val r = mat(); Imgproc.resize(g, r, Size(), sc, sc, Imgproc.INTER_AREA)
        val f = mat(); r.convertTo(f, CvType.CV_32F)
        val s = if (sigma > 0) mat().also { blur(f, it, sigma) } else f
        val gx = mat(); val gy = mat()
        Imgproc.Sobel(s, gx, CvType.CV_32F, 1, 0)
        Imgproc.Sobel(s, gy, CvType.CV_32F, 0, 1)
        Core.magnitude(gx, gy, out)
    }
    return out
}

/** Ritorna [a b tx c d ty] (sfondo -> fuoco, coordinate di questa risoluzione) oppure null se la registrazione non è credibile. */
private fun register(fuoco: Mat, sfondo: Mat): DoubleArray? {
    val sc = 806.0 / max(fuoco.cols(), fuoco.rows()).toDouble()   // in Python: 0.4 su 2016 px
    val a = prepReg(sfondo, sc, 0.0)
    val b = prepReg(fuoco, sc, 2.4)                               // 6 px * 0.4
    val w = doubleArrayOf(1 / 1.06, 0.0, 0.0, 0.0, 1 / 1.06, 0.0)
    try {
        for (lvl in doubleArrayOf(0.25, 0.5, 1.0)) {
            val ai = Mat(); val bi = Mat(); val wl = Mat(2, 3, CvType.CV_32F)
            Imgproc.resize(a, ai, Size(), lvl, lvl, Imgproc.INTER_AREA)
            Imgproc.resize(b, bi, Size(), lvl, lvl, Imgproc.INTER_AREA)
            wl.put(0, 0, floatArrayOf(
                w[0].toFloat(), w[1].toFloat(), (w[2] * lvl).toFloat(),
                w[3].toFloat(), w[4].toFloat(), (w[5] * lvl).toFloat()))
            val none = Mat()
            try {
                Video.findTransformECC(ai, bi, wl, Video.MOTION_AFFINE,
                    TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 200, 1e-7), none, 5)
            } finally { ai.release(); bi.release(); none.release() }
            val fa = FloatArray(6); wl.get(0, 0, fa); wl.release()
            w[0] = fa[0].toDouble(); w[1] = fa[1].toDouble(); w[2] = fa[2] / lvl
            w[3] = fa[3].toDouble(); w[4] = fa[4].toDouble(); w[5] = fa[5] / lvl
        }
    } catch (e: Exception) {
        return null
    } finally { a.release(); b.release() }
    w[2] /= sc; w[5] /= sc
    // controllo di sensatezza: scala e rotazione plausibili tra due scatti consecutivi
    val det = abs(w[0] * w[4] - w[1] * w[3])
    val scala = 1.0 / sqrt(det)
    val rot = Math.toDegrees(-atan2(w[3], w[0]))
    if (scala.isNaN() || scala < 0.85 || scala > 1.35 || abs(rot) > 6.0) return null
    return w
}

// ---------------------------------------------------------------------------------------------
// Mappa di sfocatura (mappa_fuoco.py): stima_blur, filtro guidato
// ---------------------------------------------------------------------------------------------
/** Ritorna (gray32 a scala sc, sigma, affidabilità). Chi chiama rilascia i tre Mat. */
private fun stimaBlur(bgr: Mat, sc: Double, raggio: Double): Triple<Mat, Mat, Mat> {
    val g = Mat(); val sig = Mat(); val den = Mat()
    scoped {
        val gr = mat(); Imgproc.cvtColor(bgr, gr, Imgproc.COLOR_BGR2GRAY)
        val gs = mat(); Imgproc.resize(gr, gs, Size(), sc, sc, Imgproc.INTER_AREA)
        gs.convertTo(g, CvType.CV_32F)
        fun grad(s: Double): Mat {
            val q = mat(); blur(g, q, s)
            val gx = mat(); val gy = mat(); val m = mat()
            Imgproc.Sobel(q, gx, CvType.CV_32F, 1, 0)
            Imgproc.Sobel(q, gy, CvType.CV_32F, 0, 1)
            Core.magnitude(gx, gy, m)
            return m
        }
        val ma = grad(1.0); val mb = grad(2.0)
        val dil = mat(); Imgproc.dilate(ma, dil, track(Mat.ones(5, 5, CvType.CV_8U)))
        val c1 = mat(); Core.compare(ma, dil, c1, Core.CMP_GE)
        val c2 = mat(); Core.compare(ma, Scalar(6.0), c2, Core.CMP_GT)
        val picco = mat(); Core.bitwise_and(c1, c2, picco)
        val mbm = mat(); Core.max(mb, Scalar(1e-3), mbm)
        val r = mat(); Core.divide(ma, mbm, r); clip(r, 1.0005, 2.0)
        val r2 = mat(); Core.multiply(r, r, r2)
        val num = mat(); r2.convertTo(num, CvType.CV_32F, -1.0, 4.0); Core.max(num, Scalar(0.0), num)
        val dd = mat(); r2.convertTo(dd, CvType.CV_32F, 1.0, -1.0)
        val q = mat(); Core.divide(num, dd, q)
        val sg = mat(); Core.sqrt(q, sg)
        val w = track(Mat.zeros(ma.size(), CvType.CV_32F)); ma.copyTo(w, picco)
        val sw = mat(); Core.multiply(sg, w, sw)
        val ns = mat(); blur(sw, ns, raggio)
        blur(w, den, raggio)
        val dmax = mat(); Core.max(den, Scalar(1e-6), dmax)
        val qq = mat(); Core.divide(ns, dmax, qq)
        val ok = mat(); Core.compare(den, Scalar(1e-3), ok, Core.CMP_GT)
        sig.create(den.rows(), den.cols(), CvType.CV_32F); sig.setTo(Scalar(0.0))
        qq.copyTo(sig, ok)
    }
    return Triple(g, sig, den)
}

/** Filtro guidato (He et al.). */
private fun guided(guide: Mat, p: Mat, r: Int, eps: Double, out: Mat) {
    scoped {
        val k = Size((2 * r + 1).toDouble(), (2 * r + 1).toDouble())
        fun box(s: Mat): Mat {
            val d = mat()
            Imgproc.boxFilter(s, d, -1, k, Point(-1.0, -1.0), true, Core.BORDER_REFLECT)
            return d
        }
        val mI = box(guide); val mp = box(p)
        val gp = mat(); Core.multiply(guide, p, gp); val bgp = box(gp)
        val t1 = mat(); Core.multiply(mI, mp, t1)
        val cov = mat(); Core.subtract(bgp, t1, cov)
        val gg = mat(); Core.multiply(guide, guide, gg); val bgg = box(gg)
        val t2 = mat(); Core.multiply(mI, mI, t2)
        val v0 = mat(); Core.subtract(bgg, t2, v0)
        val v = mat(); Core.add(v0, Scalar(eps), v)
        val a = mat(); Core.divide(cov, v, a)
        val t3 = mat(); Core.multiply(a, mI, t3)
        val b = mat(); Core.subtract(mp, t3, b)
        val ba = box(a); val bb = box(b)
        val t4 = mat(); Core.multiply(ba, guide, t4)
        Core.add(t4, bb, out)
    }
}




/** Sfocatura gaussiana dello sfondo reale, come frazione del lato lungo di LOW (stima_blur_sfondo). */
private fun estimateSb(fw: Mat, bg: Mat, aw: Mat): Double {
    var res = 0.006
    scoped {
        val k = LOW / max(fw.cols(), fw.rows()).toDouble()
        val lw = max(8, (fw.cols() * k).roundToInt()); val lh = max(8, (fw.rows() * k).roundToInt())
        fun g32(m: Mat): Mat {
            val gr = mat(); Imgproc.cvtColor(m, gr, Imgproc.COLOR_BGR2GRAY)
            val rs = mat(); Imgproc.resize(gr, rs, Size(lw.toDouble(), lh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            val f = mat(); rs.convertTo(f, CvType.CV_32F)
            return f
        }
        val f = g32(fw); val s = g32(bg)
        val al = mat(); sampleBand(aw, lw, lh, 0, 0, lw, lh, al)
        val z0 = mat(); Core.compare(al, Scalar(0.02), z0, Core.CMP_LT)
        val z = mat(); Imgproc.erode(z0, z, track(Mat.ones(15, 15, CvType.CV_8U)))
        if (Core.countNonZero(z) >= 500) {
            val bl = mat(); val d = mat(); val d2 = mat()
            var best = 1e18; var bs = 3.0; var sg = 1.0
            while (sg < 25.0) {
                blur(f, bl, sg)
                Core.subtract(bl, s, d); Core.multiply(d, d, d2)
                val e = Core.mean(d2, z).`val`[0]
                if (e < best) { best = e; bs = sg }
                sg += 0.5
            }
            res = bs / LOW
        }
    }
    return res
}

// ---------------------------------------------------------------------------------------------
// Composizione (composizione.py + sfocatura extra B), a bande
// ---------------------------------------------------------------------------------------------
/** sRGB <-> luce lineare, sul posto, per Mat a 3 canali CV_32F con valori 0..1. */
private fun srgbToLinear(x: Mat) = convertSrgb(x, true)
private fun linearToSrgb(x: Mat) = convertSrgb(x, false)
private fun convertSrgb(x: Mat, toLinear: Boolean) {
    scoped {
        val ch = ArrayList<Mat>(); Core.split(x, ch); ch.forEach { track(it) }
        for (c in ch) {
            clip(c, 0.0, 1.0)
            val lo = mat(); val hi = mat(); val msk = mat()
            if (toLinear) {
                c.convertTo(lo, CvType.CV_32F, 1.0 / 12.92, 0.0)
                c.convertTo(hi, CvType.CV_32F, 1.0 / 1.055, 0.055 / 1.055); Core.pow(hi, 2.4, hi)
                Core.compare(c, Scalar(0.04045), msk, Core.CMP_LE)
            } else {
                c.convertTo(lo, CvType.CV_32F, 12.92, 0.0)
                Core.pow(c, 1.0 / 2.4, hi); hi.convertTo(hi, CvType.CV_32F, 1.055, -0.055)
                Core.compare(c, Scalar(0.0031308), msk, Core.CMP_LE)
            }
            lo.copyTo(hi, msk); hi.copyTo(c)
        }
        Core.merge(ch, x)
    }
}


private class LvCache {
    var mappa: Mat? = null          // profondità con i ritocchi del pennello (1 = nitido)
    val applied = ArrayList<FloatArray>()
}

/** Livelli pronti per il rendering (tutte le mappe alla risoluzione di lavoro, bordi già sfumati). */
private class Lv(
    val bg1: Mat,       // maschera 0/1 sfumata: sfondo, sorgente delle sfocature e occlusione delle luci
    val scene: Mat,     // livello continuo 0..4 dei livelli dietro (somma delle maschere 0/1, 1/2, 2/3, 3/4)
    val a1: Mat?,       // alpha del livello davanti -1, già sfocato col suo raggio (null se non ci sono livelli davanti)
    val a2: Mat?,       // alpha del livello davanti -2
    val w1: Mat?,       // zona del solo livello -1 (bordo netto): da qui si prende il suo colore
    val w2: Mat?,       // zona del livello -2
    val fd: Mat?        // zona da ricostruire sotto i livelli davanti
) {
    fun release() { bg1.release(); scene.release(); a1?.release(); a2?.release(); w1?.release(); w2?.release(); fd?.release() }
}

private class Frame(val aS: Mat) {
    val ringS = Mat()
    val bS = ArrayList<Mat>()          // sfondo sintetico a bassa risoluzione (canali B,G,R)
    val fondoBlur = ArrayList<Mat>()   // sfondo completo con sfocatura extra (solo se B > 0)
    var ringSig: DoubleArray? = null  // sigma di ogni cerchio (da maschere a bordo fisso, indipendenti da M)
    val sig = DoubleArray(NB + 1)      // sigma (px a piena risoluzione) dei livelli 0..4
    val behind = ArrayList<Mat>()      // la foto a bassa risoluzione ricostruita sotto i livelli davanti (B,G,R)
    val frontCol = ArrayList<Mat>()    // colore sfocato dei livelli davanti -1 e -2 (3 canali ciascuno)
    val tF = DoubleArray(3)            // quanto il colore del livello davanti è sfocato (0 = nitido, 1 = sfocato), indice 1..2
    val strati = ArrayList<Mat>()      // sfocatura a strati: per ogni gradino, dal più lontano, [B, G, R, alfa]
    val mid = ArrayList<Mat>()         // livelli intermedi 1/4, 1/2, 3/4 (B,G,R per ciascuno), solo se c'è il pennello LIVELLO
    fun release() {
        aS.release(); ringS.release()
        for (m in bS) m.release(); for (m in fondoBlur) m.release(); for (m in mid) m.release(); for (m in strati) m.release()
        for (m in behind) m.release(); for (m in frontCol) m.release()
        bS.clear(); fondoBlur.clear(); mid.clear(); behind.clear(); frontCol.clear()
    }
}

/**
 * Compone alla risoluzione di 'bg'. Le mappe a bassa risoluzione sono calcolate una volta per risoluzione;
 * l'elaborazione a piena risoluzione avviene a bande orizzontali, così la memoria resta limitata anche con foto grandi.
 */
private class Composer(private val fuoco: Mat, private val bg: Mat, private val wm: DoubleArray, sbFrac: Double) {
    val W = bg.cols(); val H = bg.rows()
    private val k = LOW / max(W, H).toDouble()
    val ws = max(8, (W * k).roundToInt()); val hs = max(8, (H * k).roundToInt())
    val sbS = sbFrac * LOW
    private val fsLow = ArrayList<Mat>()
    private val ssLow = ArrayList<Mat>()
    private val gains = ArrayList<Mat>()

    init {
        scoped {
            val fl = mat(); Imgproc.resize(fuoco, fl, Size(ws.toDouble(), hs.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            val flw = mat(); warpBand(fl, wm, ws.toDouble() / W, 0, 0, ws, hs, flw, Imgproc.INTER_LINEAR)
            val bl = mat(); Imgproc.resize(bg, bl, Size(ws.toDouble(), hs.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            val fch = ArrayList<Mat>(); Core.split(flw, fch); fch.forEach { track(it) }
            val bch = ArrayList<Mat>(); Core.split(bl, bch); bch.forEach { track(it) }
            val sL = max(3.0, 2.0 * sbS)
            for (c in 0..2) {
                val fs = Mat(); fch[c].convertTo(fs, CvType.CV_32F); fsLow.add(fs)
                val ss = Mat(); bch[c].convertTo(ss, CvType.CV_32F); ssLow.add(ss)
                // correzione tonale a bassa frequenza: la foto a fuoco prende luminosità/colore dello sfondo reale
                val b1 = mat(); blur(ss, b1, sL); val n1 = mat(); Core.add(b1, Scalar(1.0), n1)
                val b2 = mat(); blur(fs, b2, sL); val n2 = mat(); Core.add(b2, Scalar(1.0), n2)
                val g = Mat(); Core.divide(n1, n2, g); clip(g, 0.8, 1.25); gains.add(g)
            }
        }
    }

    /** Cerchi (cx, cy, r) in px della seconda foto, rilevati una sola volta con la trasformata di Hough. */
    @Volatile var ringSens = RING_SENS                          // soglia di Hough scelta dal cursore: più bassa = più luci
    private var cCache: List<DoubleArray>? = null
    private var cSens = Double.NaN
    private val candidates: List<DoubleArray>               // cx, cy, rA, r2
        get() {
            val c0 = cCache
            if (c0 != null && cSens == ringSens) return c0
            val n = detectCircles(ringSens).map { doubleArrayOf(it[0], it[1], misuraRa(it[0], it[1], it[2]), it[2]) }
            cCache = n; cSens = ringSens
            return n
        }
    @Volatile var active: List<DoubleArray>? = null           // luci dopo i ritocchi dell'utente
    private val circles: List<DoubleArray> get() = active ?: candidates

    private fun distSeg(cx: Double, cy: Double, ax: Double, ay: Double, bx: Double, by: Double): Double {
        val dx = bx - ax; val dy = by - ay
        val l2 = dx * dx + dy * dy
        val t = if (l2 <= 1e-9) 0.0 else (((cx - ax) * dx + (cy - ay) * dy) / l2).coerceIn(0.0, 1.0)
        return Math.hypot(cx - (ax + t * dx), cy - (ay + t * dy))
    }

    /** Luci candidate (dal secondo scatto) con i ritocchi: 410 toglie le luci sotto il pennello, 411 ne aggiunge una. */
    fun lightList(strokes: List<FloatArray>?): List<DoubleArray> {
        val out = ArrayList<DoubleArray>(candidates.map { it.clone() })
        val lung = max(W, H).toDouble()
        for (st in strokes.orEmpty()) {
            val code = st[0].toInt()
            if (st.size < 4) continue
            if (code == 410) {
                val rr = st[1] * lung
                // la gomma cancella tutte le luci toccate dal tratto, anche tra un punto campionato e il successivo
                out.removeAll { l ->
                    val reach = rr + 0.5 * l[3]
                    var hit = false
                    var px0 = Double.NaN; var py0 = 0.0
                    var i = 2
                    while (i + 1 < st.size && !hit) {
                        val px = st[i] * W.toDouble(); val py = st[i + 1] * H.toDouble()
                        hit = if (px0.isNaN()) Math.hypot(l[0] - px, l[1] - py) <= reach else distSeg(l[0], l[1], px0, py0, px, py) <= reach
                        px0 = px; py0 = py; i += 2
                    }
                    hit
                }
            } else if (code == 411) {
                val px = st[2] * W.toDouble(); val py = st[3] * H.toDouble(); val r2 = max(4.0, st[1] * lung)
                out.add(doubleArrayOf(px, py, misuraRa(px, py, r2), r2))
            }
        }
        return out
    }

    /** Raggio del disco nella foto a fuoco, nello stesso punto: dove la luce supera lo sfondo di almeno un quarto del suo picco. */
    private fun misuraRa(cx: Double, cy: Double, r2: Double): Double {
        var res = 0.55 * r2
        scoped {
            val half = ceil(2.2 * r2).toInt() + 2
            val x0 = max(0, cx.toInt() - half); val y0 = max(0, cy.toInt() - half)
            val x1 = minOf(W, cx.toInt() + half + 1); val y1 = minOf(H, cy.toInt() + half + 1)
            if (x1 - x0 >= 8 && y1 - y0 >= 8) {
                val c8 = mat(); warpBand(fuoco, wm, 1.0, x0, y0, x1 - x0, y1 - y0, c8, Imgproc.INTER_LINEAR)
                val g = mat(); Imgproc.cvtColor(c8, g, Imgproc.COLOR_BGR2GRAY)
                val gb = mat(); Imgproc.GaussianBlur(g, gb, Size(0.0, 0.0), 1.5)
                val lx = (cx - x0).toInt().coerceIn(0, gb.cols() - 1); val ly = (cy - y0).toInt().coerceIn(0, gb.rows() - 1)
                val rx = max(0, lx - 2); val ry = max(0, ly - 2)
                val v0 = Core.mean(track(gb.submat(Rect(rx, ry, minOf(5, gb.cols() - rx), minOf(5, gb.rows() - ry))))).`val`[0]
                val ring = track(Mat.zeros(gb.rows(), gb.cols(), CvType.CV_8U))
                Imgproc.circle(ring, Point(cx - x0, cy - y0), (2.0 * r2).roundToInt(), Scalar(255.0), max(1, (0.4 * r2).roundToInt()))
                val vr = Core.mean(gb, ring).`val`[0]
                if (v0 - vr > 12.0) {
                    val bin = mat(); Imgproc.threshold(gb, bin, vr + 0.25 * (v0 - vr), 255.0, Imgproc.THRESH_BINARY)
                    val lbl = mat(); val stats = mat(); val cent = mat()
                    Imgproc.connectedComponentsWithStats(bin, lbl, stats, cent, 8, CvType.CV_32S)
                    val l0 = lbl.get(ly, lx)[0].toInt()
                    if (l0 > 0) {
                        val area = stats.get(l0, Imgproc.CC_STAT_AREA)[0]
                        res = (Math.sqrt(area / Math.PI) * 1.1).coerceIn(0.3 * r2, 1.0 * r2)
                    }
                }
            }
        }
        return res
    }

    private fun detectCircles(sens: Double): List<DoubleArray> {
        val res = ArrayList<DoubleArray>()
        scoped {
            val sc = minOf(1.0, 1500.0 / max(W, H))
            val small = mat(); if (sc < 1.0) Imgproc.resize(bg, small, Size(0.0, 0.0), sc, sc, Imgproc.INTER_AREA) else bg.copyTo(small)
            val gray = mat(); Imgproc.cvtColor(small, gray, Imgproc.COLOR_BGR2GRAY)
            val g2 = mat(); Imgproc.GaussianBlur(gray, g2, Size(5.0, 5.0), 1.5)
            val sh = small.rows()
            val cc = mat()
            Imgproc.HoughCircles(g2, cc, Imgproc.HOUGH_GRADIENT, 1.0, max(5.0, sh * 0.02), 100.0, sens,
                max(3, (sh * 0.01).toInt()), (sh * 0.12).toInt())
            for (i in 0 until minOf(cc.cols(), RING_MAX)) { val v = cc.get(0, i); res.add(doubleArrayOf(v[0] / sc, v[1] / sc, v[2] / sc)) }
            // Macchie chiare quasi rotonde: prendono anche dischi minuscoli, ma danno falsi positivi: spento di norma.
            if (RING_USE_BLOBS) {
            val g32 = mat(); g2.convertTo(g32, CvType.CV_32F)
            val loc = mat(); Imgproc.GaussianBlur(g32, loc, Size(0.0, 0.0), max(8.0, sh * 0.03))
            val dif = mat(); Core.subtract(g32, loc, dif)
            val bin = mat(); Imgproc.threshold(dif, bin, RING_BLOB_THR, 255.0, Imgproc.THRESH_BINARY)
            val b8 = mat(); bin.convertTo(b8, CvType.CV_8U)
            val lbl = mat(); val stats = mat(); val cent = mat()
            val n = Imgproc.connectedComponentsWithStats(b8, lbl, stats, cent, 8, CvType.CV_32S)
            val hough = res.size
            for (i in 1 until n) {
                if (res.size >= RING_MAX) break
                val area = stats.get(i, Imgproc.CC_STAT_AREA)[0]
                val w = stats.get(i, Imgproc.CC_STAT_WIDTH)[0]; val h = stats.get(i, Imgproc.CC_STAT_HEIGHT)[0]
                val rEq = Math.sqrt(area / Math.PI)
                if (rEq < 3.0 || rEq > sh * 0.12) continue
                val bb = max(w, h)
                if (area / (Math.PI * (bb / 2) * (bb / 2)) < 0.6 || w / h !in 0.6..1.6) continue     // solo forme rotonde
                val cx = cent.get(i, 0)[0] / sc; val cy = cent.get(i, 1)[0] / sc; val r = rEq * 1.15 / sc
                var doppio = false
                for (k in 0 until hough) { val c0 = res[k]; if (Math.hypot(cx - c0[0], cy - c0[1]) < 0.8 * max(r, c0[2])) { doppio = true; break } }
                if (!doppio) res.add(doubleArrayOf(cx, cy, r))
            }
            }
        }
        return res
    }

    fun numCircles(): Int = circles.size

    /**
     * Sigma della sfocatura (px a piena risoluzione) nella zona della luce. Il livello è netto (0..5) e si ricava dalla
     * media di ogni maschera su metà disco: così la dimensione non dipende dalla sfumatura dei bordi (M). 0 = nitido.
     */
    private fun livelloAt(m: List<Mat>, cx: Double, cy: Double, r: Double): Int {
        val cols = m[0].cols(); val rows = m[0].rows()
        val ux = cx / W * cols; val uy = cy / H * rows
        val rm = max(2.0, 0.5 * r * cols / W)
        val x0 = max(0, (ux - rm).toInt()); val y0 = max(0, (uy - rm).toInt())
        val x1 = minOf(cols, (ux + rm).toInt() + 1); val y1 = minOf(rows, (uy + rm).toInt() + 1)
        if (x1 - x0 < 1 || y1 - y0 < 1) return 0
        var livello = 0
        for (k in 0 until NB) {                                   // maschere dei livelli dietro: indici 2..5 (coppie 0/1, 1/2, 2/3, 3/4)
            val roi = m[2 + k].submat(y0, y1, x0, x1)
            val media = Core.mean(roi).`val`[0]
            roi.release()
            if (media > 0.5) livello = k + 1 else break          // le maschere sono annidate: si ferma alla prima che non copre
        }
        return livello
    }

    private fun sigmaAt(fr: Frame, m: List<Mat>, cx: Double, cy: Double, r: Double): Double = fr.sig[livelloAt(m, cx, cy, r)]

    /** Sigma di ogni cerchio dalla profondità dipinta (mp = [maschera, profondità]), divisa in 4 gradini. */
    fun preparaAnelli(fr: Frame, mp: Mat) {
        val lv = Mat(); mp.convertTo(lv, CvType.CV_32F, -4.0, 4.0)
        val gradini = List(6) { k -> Mat().also { Imgproc.threshold(lv, it, max(0, k - 2) + 0.5, 1.0, Imgproc.THRESH_BINARY) } }
        fr.ringSig = DoubleArray(circles.size) { sigmaAt(fr, gradini, circles[it][0], circles[it][1], circles[it][2]) }
        gradini.forEach { it.release() }; lv.release()
    }

    /** Somma in luce lineare i dischi della seconda foto, alla dimensione data dal livello, sulle sole bande che li toccano. */
    private fun aggiungiAnelli(accs: List<Mat>, fr: Frame, occl: Mat, x0: Int, y0: Int, bw: Int, bh: Int) {
        val lista = ArrayList<DoubleArray>()
        for ((idx, cc) in circles.withIndex()) {
            val sg = fr.ringSig?.getOrNull(idx) ?: 0.0
            val r2 = cc[3]                                       // raggio del disco nel secondo scatto: è la sorgente
            if (sg < 0.5 || r2 > 520) continue
            // Quando la sfocatura sintetica del livello uguaglia quella ottica del secondo scatto (sbS), k = 1 e il disco
            // resta com'è; con meno sfocatura si rimpicciolisce (nitido), con più si ingrandisce (più tenue).
            val sigRef = max(1.0, sbS / LOW * max(W, H))
            val k0 = (sg / sigRef).coerceIn(0.3, 5.0)
            val R = r2 * k0; val e = 1.5 * R + 2
            if (cc[0] + e < x0 || cc[0] - e > x0 + bw || cc[1] + e < y0 || cc[1] - e > y0 + bh) continue
            lista.add(doubleArrayOf(cc[0], cc[1], r2, R))
        }
        if (lista.isEmpty()) return
        scoped {
            val bgr = mat(); Core.merge(accs, bgr); bgr.convertTo(bgr, CvType.CV_32F, 1.0 / 255.0, 0.0)
            srgbToLinear(bgr)
            for (c in lista) {
                val cx = c[0]; val cy = c[1]; val r = c[2]; val R = c[3]; val k = R / r
                val hh = ceil(1.5 * r).toInt() + 3
                val sx0 = max(0, cx.toInt() - hh); val sy0 = max(0, cy.toInt() - hh)
                val sx1 = minOf(W, cx.toInt() + hh + 1); val sy1 = minOf(H, cy.toInt() + hh + 1)
                if (sx1 - sx0 < 4 || sy1 - sy0 < 4) continue
                val crop = mat(); track(bg.submat(sy0, sy1, sx0, sx1)).convertTo(crop, CvType.CV_32FC3, 1.0 / 255.0)       // il disco viene dal secondo scatto
                srgbToLinear(crop)
                // sfondo da sottrarre: media + mezza deviazione standard sull'anello attorno alla luce
                val ring = track(Mat.zeros(crop.rows(), crop.cols(), CvType.CV_8U))
                Imgproc.circle(ring, Point(cx - sx0, cy - sy0), (1.95 * r).roundToInt(), Scalar(255.0), max(1, (0.3 * r).roundToInt()))
                val mean = MatOfDouble(); val std = MatOfDouble(); Core.meanStdDev(crop, mean, std, ring)
                val mu = mean.toArray(); val sd = std.toArray(); mean.release(); std.release()
                val sub = Scalar(mu[0] + 0.52 * sd[0], mu[1] + 0.52 * sd[1], mu[2] + 0.52 * sd[2])
                if (k < 1.0) Imgproc.GaussianBlur(crop, crop, Size(0.0, 0.0), 0.5 / k)      // antialias nel rimpicciolire
                val half = 1.5 * R + 2
                val rx0 = max(x0, floor(cx - half).toInt()); val ry0 = max(y0, floor(cy - half).toInt())
                val rx1 = minOf(x0 + bw, ceil(cx + half).toInt()); val ry1 = minOf(y0 + bh, ceil(cy + half).toInt())
                val rw = rx1 - rx0; val rh = ry1 - ry0
                if (rw < 2 || rh < 2) continue
                val tm = track(Mat(2, 3, CvType.CV_64F))
                tm.put(0, 0, k, 0.0, k * (sx0 - cx) + cx - rx0, 0.0, k, k * (sy0 - cy) + cy - ry0)
                val warped = mat()
                Imgproc.warpAffine(crop, warped, tm, Size(rw.toDouble(), rh.toDouble()),
                    if (k >= 1.0) Imgproc.INTER_CUBIC else Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE)
                if (RING_SHARPEN > 0) {
                    val soft = mat(); Imgproc.GaussianBlur(warped, soft, Size(0.0, 0.0), max(1.0, 0.6 * k))
                    val d = mat(); Core.subtract(warped, soft, d); Core.addWeighted(warped, 1.0, d, RING_SHARPEN, 0.0, warped)
                }
                val light = mat(); Core.subtract(warped, sub, light); Core.max(light, Scalar(0.0, 0.0, 0.0), light)
                if (RING_HIGHLIGHT > 1.0) {
                    // i nuclei vicini al fondo scala sono stati tagliati dal sensore: la luce vera era più alta
                    val sp = ArrayList<Mat>(); Core.split(light, sp); sp.forEach { track(it) }
                    val pk = mat(); Core.max(sp[0], sp[1], pk); Core.max(pk, sp[2], pk)
                    val t = mat(); pk.convertTo(t, CvType.CV_32F, 1.0 / 0.45, -0.5 / 0.45); clip(t, 0.0, 1.0)
                    val t2 = mat(); Core.multiply(t, t, t2)
                    val u = mat(); t.convertTo(u, CvType.CV_32F, -2.0, 3.0)
                    val sm = mat(); Core.multiply(t2, u, sm)
                    val f = mat(); sm.convertTo(f, CvType.CV_32F, RING_HIGHLIGHT - 1.0, 1.0)
                    val f3 = mat(); Core.merge(listOf(f, f, f), f3)
                    Core.multiply(light, f3, light)
                }
                // maschera radiale: piena fino a 1,15R, sfuma a 1,5R
                val mk0 = track(Mat.zeros(rh, rw, CvType.CV_32F))
                Imgproc.circle(mk0, Point(cx - rx0, cy - ry0), (1.325 * R).roundToInt(), Scalar(1.0), -1)
                val mk1 = mat(); Imgproc.GaussianBlur(mk0, mk1, Size(0.0, 0.0), max(1.0, 0.1 * R))
                val occ = track(occl.submat(ry0 - y0, ry1 - y0, rx0 - x0, rx1 - x0))      // il soggetto copre le luci
                val occ2 = mat(); occ.convertTo(occ2, CvType.CV_32F, 1.0 - RING_OVER, RING_OVER)
                val wmk = mat(); Core.multiply(mk1, occ2, wmk)
                wmk.convertTo(wmk, CvType.CV_32F, minOf(2.5, Math.pow(k, -RING_EXP)) * RING_GAIN, 0.0)
                val w3 = mat(); Core.merge(listOf(wmk, wmk, wmk), w3)
                Core.multiply(light, w3, light)
                val dst = track(bgr.submat(ry0 - y0, ry1 - y0, rx0 - x0, rx1 - x0))
                Core.add(dst, light, dst)
            }
            linearToSrgb(bgr); bgr.convertTo(bgr, CvType.CV_32F, 255.0, 0.0)
            val sp = ArrayList<Mat>(); Core.split(bgr, sp); sp.forEach { track(it) }
            for (c in 0..2) sp[c].copyTo(accs[c])
        }
    }

    var sagoma: Mat? = null                               // vedi BokehJob.autoSagoma

    fun build(lv: Lv, sl: DoubleArray, anelli: Boolean = false): Frame {
        val fr = Frame(Mat())
        scoped {
            val wbg0 = mat(); sampleBand(lv.bg1, ws, hs, 0, 0, ws, hs, wbg0)
            val fdL: Mat? = lv.fd?.let { val x = mat(); sampleBand(it, ws, hs, 0, 0, ws, hs, x); x }
            // sorgente della sfocatura: lo sfondo più la zona ricostruita sotto i livelli davanti, senza la fascia di bordo (dove il colore del soggetto sbava)
            val wbgSrc = mat(); if (fdL != null) Core.max(wbg0, fdL, wbgSrc) else wbg0.copyTo(wbgSrc)
            val wbg = mat(); Imgproc.erode(wbgSrc, wbg, track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(5.0, 5.0))))
            // 1 = può colorare lo sfondo (fuori dalle sagome dei corpi pieni)
            val fuoriSagoma: Mat? = sagoma?.let {
                val x = mat(); sampleBand(it, ws, hs, 0, 0, ws, hs, x)
                val y = mat(); x.convertTo(y, CvType.CV_32F, -1.0, 1.0); clip(y, 0.0, 1.0); y
            }
            fuoriSagoma?.let { Core.multiply(wbg, it, wbg) }
            // con gli anelli la sfocatura parte da una foto senza le luci originali (sostituite dallo sfondo attorno)
            val src: List<Mat> = if (anelli && circles.isNotEmpty()) {
                val cl = fsLow.map { val x = mat(); it.copyTo(x); x }
                val ls = ws.toDouble() / W
                for (cc in circles) {
                    val cx = cc[0] * ls; val cy = cc[1] * ls; val r = cc[2] * ls
                    // si puliscono solo le luci che stanno nello sfondo: sul soggetto un cerchio falso lascerebbe una macchia
                    if (wbg0.get(cy.toInt().coerceIn(0, hs - 1), cx.toInt().coerceIn(0, ws - 1))[0] < 0.5) continue
                    val mg = (r * 2.2 + 4).toInt()
                    val rx0 = max(0, cx.toInt() - mg); val ry0 = max(0, cy.toInt() - mg)
                    val rx1 = minOf(ws, cx.toInt() + mg + 1); val ry1 = minOf(hs, cy.toInt() + mg + 1)
                    if (rx1 - rx0 < 4 || ry1 - ry0 < 4) continue
                    val rect = Rect(rx0, ry0, rx1 - rx0, ry1 - ry0)
                    val ring = track(Mat.zeros(rect.height, rect.width, CvType.CV_8U))
                    Imgproc.circle(ring, Point(cx - rx0, cy - ry0), (1.95 * r).roundToInt(), Scalar(255.0), max(1, (0.3 * r).roundToInt()))
                    val disc = track(Mat.zeros(rect.height, rect.width, CvType.CV_32F))
                    Imgproc.circle(disc, Point(cx - rx0, cy - ry0), (1.35 * r).roundToInt(), Scalar(1.0), -1)
                    val dsoft = mat(); blur(disc, dsoft, max(1.0, 0.15 * r))
                    val inv = mat(); dsoft.convertTo(inv, CvType.CV_32F, -1.0, 1.0)
                    for (c in 0..2) {
                        val roi = track(cl[c].submat(rect))
                        val bv = Core.mean(roi, ring).`val`[0]
                        val a = mat(); Core.multiply(roi, inv, a)
                        val b = mat(); dsoft.convertTo(b, CvType.CV_32F, bv, 0.0)
                        Core.add(a, b, roi)
                    }
                }
                cl
            } else fsLow
            // la scena dietro i livelli davanti: la foto con la zona degli oggetti davanti ricostruita dai pixel attorno (i livelli sfocati partono da qui)
            var srcB: List<Mat> = src
            if (lv.a1 != null && fdL != null) {
                val known = mat(); fdL.convertTo(known, CvType.CV_32F, -1.0, 1.0)
                val scales = doubleArrayOf(120.0, 50.0, 20.0, 8.0, 3.0)
                for (c in 0..2) fr.behind.add(fillMulti(src[c], known, scales))
                srcB = fr.behind
            }
            for (n in 1..NB) {                                    // livelli dietro 1..4 (sl: sigma LOW dei 7 livelli -2..4)
                val sg = max(1.8, sl[n + 2])
                fr.sig[n] = sg * W / ws.toDouble()               // almeno 1,8 px: deve riempire la fascia esclusa
                val d = mat(); blur(wbg, d, sg); val den = mat(); Core.add(d, Scalar(0.02), den)
                for (c in 0..2) {
                    val fw = mat(); Core.multiply(srcB[c], wbg, fw, 1.0, CvType.CV_32F)
                    val fb = mat(); blur(fw, fb, sg)
                    val fs = mat(); Core.addWeighted(fb, 1.0, srcB[c], 0.02, 0.0, fs)   // 2% della foto: niente buchi scuri dove mancano sorgenti
                    val out = Mat(); Core.divide(fs, den, out); fr.mid.add(out)
                }
            }
            // SFOCATURA A STRATI: ogni gradino si sfoca insieme alla propria sagoma, così anche il contorno si ammorbidisce
            val liv = mat(); sampleBand(lv.scene, ws, hs, 0, 0, ws, hs, liv)
            // chi colora lo sfondo: tutto tranne il soggetto nitido e il suo orlo (altrimenti gli fa un alone attorno)
            val sfondo = mat(); liv.convertTo(sfondo, CvType.CV_32F, 2.0, -1.0); clip(sfondo, 0.0, 1.0)
            val netto = mat(); Imgproc.threshold(liv, netto, 0.5, 1.0, Imgproc.THRESH_BINARY)
            val lato = (Math.round(9.0 * max(ws, hs) / 1000.0).toInt() or 1).coerceAtLeast(3).toDouble()
            Imgproc.erode(netto, netto, track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(lato, lato))))
            Core.multiply(sfondo, netto, sfondo)
            fuoriSagoma?.let { Core.multiply(sfondo, it, sfondo) }
            var k = 3.5
            while (k > 0.4) {                                    // dal più lontano al più vicino
                val sg = max(0.8, sl[6] * Math.pow(k / 4.0, 1.5))
                val cov = mat(); liv.convertTo(cov, CvType.CV_32F, -2.0, 2.0 * (k + 0.5)); clip(cov, 0.0, 1.0)
                val peso = mat(); Core.multiply(cov, sfondo, peso); Core.add(peso, Scalar(0.001), peso)
                val den = mat(); blur(peso, den, sg)
                for (c in 0..2) {
                    val fw = mat(); Core.multiply(src[c], peso, fw, 1.0, CvType.CV_32F)
                    val fb = mat(); blur(fw, fb, sg)
                    val colore = Mat(); Core.divide(fb, den, colore); fr.strati.add(colore)
                }
                val alfa = Mat(); blur(cov, alfa, sg); alfa.convertTo(alfa, CvType.CV_32F, 1.0 / 0.9, -0.05 / 0.9); clip(alfa, 0.0, 1.0)
                fr.strati.add(alfa)
                k -= 0.5
            }
            if (lv.a1 != null && fdL != null) {
                // il colore sfocato dei due livelli davanti: solo i loro pixel, col raggio del livello (nessun colore preso dagli altri)
                for (k in 1..2) {
                    val sgm = sl[if (k == 1) 1 else 0]            // raggio del livello -1 / -2
                    fr.tF[k] = sgm.coerceIn(0.0, 1.0)
                    val wk = mat(); sampleBand(if (k == 1) lv.w1!! else lv.w2!!, ws, hs, 0, 0, ws, hs, wk)
                    val sb = max(0.3, sgm)
                    val d = mat(); blur(wk, d, sb); val den = mat(); Core.add(d, Scalar(0.02), den)
                    for (c in 0..2) {
                        val fw = mat(); Core.multiply(fsLow[c], wk, fw)
                        val fb = mat(); blur(fw, fb, sb)
                        val fs = mat(); Core.addWeighted(fb, 1.0, fsLow[c], 0.02, 0.0, fs)
                        val out = Mat(); Core.divide(fs, den, out); fr.frontCol.add(out)
                    }
                }
            }
        }
        return fr
    }

    /** La foto a fuoco allineata al fondo, alla stessa dimensione dell'anteprima (serve solo alla tinta rossa). */
    /** Ridisegna sopra il risultato i soli pixel del filo, presi dalla foto a fuoco (percorsi normalizzati 0..1). */
    fun disegnaFili(out: Mat, fili: List<FloatArray>) {
        val scala = max(W, H) / 1000.0
        val spessore = Math.round(3.2 * scala).toInt().coerceAtLeast(2)
        val margine = spessore + (4 * scala).toInt() + 2
        for (f in fili) {
            if (f.size < 4) continue
            val pts = Array(f.size / 2) { Point(f[2 * it].toDouble() * W, f[2 * it + 1].toDouble() * H) }
            val x0 = (pts.minOf { it.x }.toInt() - margine).coerceIn(0, W - 1)
            val y0 = (pts.minOf { it.y }.toInt() - margine).coerceIn(0, H - 1)
            val bw = (pts.maxOf { it.x }.toInt() + margine).coerceAtMost(W) - x0
            val bh = (pts.maxOf { it.y }.toInt() + margine).coerceAtMost(H) - y0
            if (bw < 2 || bh < 2) continue
            scoped {
                val orig = mat(); warpBand(fuoco, wm, 1.0, x0, y0, bw, bh, orig, Imgproc.INTER_LANCZOS4)
                val m = track(Mat.zeros(bh, bw, CvType.CV_8U))
                val linea = track(MatOfPoint(*Array(pts.size) { Point(pts[it].x - x0, pts[it].y - y0) }))
                Imgproc.polylines(m, listOf(linea), false, Scalar(255.0), spessore, Imgproc.LINE_AA)
                val a = mat(); m.convertTo(a, CvType.CV_32F, 1.0 / 255.0, 0.0)
                blur(a, a, 0.5 * scala)
                val a3 = mat(); Core.merge(listOf(a, a, a), a3)
                val roi = track(out.submat(Rect(x0, y0, bw, bh)))
                val so = mat(); roi.convertTo(so, CvType.CV_32F)
                val of = mat(); orig.convertTo(of, CvType.CV_32F)
                Core.subtract(of, so, of); Core.multiply(of, a3, of); Core.add(so, of, so)
                so.convertTo(roi, CvType.CV_8U)
            }
        }
    }

    /**
     * Un oggetto davanti al fuoco ha per natura un bordo sfumato: sfocando solo lo sfondo lo si taglierebbe di netto.
     * Qui si rimette la foto a fuoco sull'oggetto e sulla sua frangia (alfa 0..1 alla risoluzione di lavoro).
     */
    fun rimettiBordo(out: Mat, alfa: Mat) {
        val bandH = max(16, 1_500_000 / W)
        var y = 0
        while (y < H) {
            val bh = minOf(bandH, H - y)
            scoped {
                val a = mat(); sampleBand(alfa, W, H, 0, y, W, bh, a)
                val orig = mat(); warpBand(fuoco, wm, 1.0, 0, y, W, bh, orig, Imgproc.INTER_LANCZOS4)
                val a3 = mat(); Core.merge(listOf(a, a, a), a3)
                val roi = track(out.submat(Rect(0, y, W, bh)))
                val so = mat(); roi.convertTo(so, CvType.CV_32F)
                val of = mat(); orig.convertTo(of, CvType.CV_32F)
                Core.subtract(of, so, of); Core.multiply(of, a3, of); Core.add(so, of, so)
                so.convertTo(roi, CvType.CV_8U)
            }
            y += bh
        }
    }

    fun warpFocus(dst: Mat) { warpBand(fuoco, wm, 1.0, 0, 0, W, H, dst, Imgproc.INTER_LINEAR) }

    fun renderBand(fr: Frame, lv: Lv, x0: Int, y0: Int, bandW: Int, bandH: Int, out: Mat, anelli: Boolean = false) {
        scoped {
            val fb = mat(); warpBand(fuoco, wm, 1.0, x0, y0, bandW, bandH, fb, Imgproc.INTER_LANCZOS4)
            val fch = ArrayList<Mat>(); Core.split(fb, fch); fch.forEach { track(it) }
            fun banda(src: Mat): Mat { val x = mat(); sampleBand(src, W, H, x0, y0, bandW, bandH, x); return x }
            // Livello continuo L dei livelli dietro (0 = nitido ... 3 = sfocatura massima). Il peso di ogni livello è una "tenda"
            // centrata sul suo numero (somma sempre 1): con confini condivisi la transizione attraversa i livelli intermedi.
            val lev = banda(lv.scene)
            val sog = mat(); lev.convertTo(sog, CvType.CV_32F, -1.0 / 0.75, 1.0); clip(sog, 0.0, 1.0)     // 1 = soggetto nitido
            val alfe = List(fr.strati.size / 4) { banda(fr.strati[it * 4 + 3]) }
            val bg1 = banda(lv.bg1)
            val fdB: Mat? = lv.fd?.let { banda(it) }
            val inv: Mat? = fdB?.let { val x = mat(); it.convertTo(x, CvType.CV_32F, -1.0, 1.0); x }
            val f32s = ArrayList<Mat>()
            val accs = ArrayList<Mat>()
            for (c in 0..2) {
                val f32 = mat(); fch[c].convertTo(f32, CvType.CV_32F); f32s.add(f32)
                var s0: Mat = f32
                if (fdB != null && inv != null && fr.behind.size == 3) {      // sotto i livelli davanti non c'è il loro colore nitido ma ciò che c'è dietro
                    val b = banda(fr.behind[c])
                    val t1 = mat(); Core.multiply(f32, inv, t1); val t2 = mat(); Core.multiply(b, fdB, t2)
                    val sm = mat(); Core.add(t1, t2, sm); s0 = sm
                }
                val acc = mat(); banda(fr.mid[(NB - 1) * 3 + c]).convertTo(acc, CvType.CV_32F)
                for (s in alfe.indices) {
                    val t = mat(); banda(fr.strati[s * 4 + c]).convertTo(t, CvType.CV_32F)
                    Core.subtract(t, acc, t); Core.multiply(t, alfe[s], t); Core.add(acc, t, acc)
                }
                val t = mat(); Core.subtract(s0, acc, t); Core.multiply(t, sog, t); Core.add(acc, t, acc)
                accs.add(acc)
            }
            if (anelli && circles.isNotEmpty()) aggiungiAnelli(accs, fr, bg1, x0, y0, bandW, bandH)
            // livelli davanti, dal più lontano (-1) al più vicino (-2): ognuno si sovrappone con la propria sagoma sfocata
            if (lv.a1 != null && lv.a2 != null && fr.frontCol.size == 6) {
                for (k in 1..2) {
                    val a = banda(if (k == 1) lv.a1 else lv.a2)
                    val t = fr.tF[k]
                    for (c in 0..2) {
                        var col: Mat = f32s[c]
                        if (t > 0.02) {
                            val up = banda(fr.frontCol[(k - 1) * 3 + c])
                            val mx = mat(); Core.addWeighted(f32s[c], 1.0 - t, up, t, 0.0, mx); col = mx
                        }
                        val diff = mat(); Core.subtract(col, accs[c], diff); Core.multiply(diff, a, diff); Core.add(accs[c], diff, accs[c])
                    }
                }
            }
            val outCh = ArrayList<Mat>()
            for (a in accs) { val o8 = track(Mat()); a.convertTo(o8, CvType.CV_8U); outCh.add(o8) }
            val merged = mat(); Core.merge(outCh, merged)
            val roi = track(out.submat(y0, y0 + bandH, x0, x0 + bandW)); merged.copyTo(roi)
        }
    }

    fun release() {
        for (m in fsLow) m.release(); for (m in ssLow) m.release(); for (m in gains) m.release()
        fsLow.clear(); ssLow.clear(); gains.clear()
    }
}

/**
 * Profondità con Depth Anything V2 Small (ONNX Runtime) e mappa di partenza: bianco = nitido, nero = massima
 * sfocatura. Regola: si sfoca solo ciò che sta DIETRO il soggetto a fuoco; davanti e al suo livello resta com'è.
 */
object ModelloProfondita {
    @Volatile var contesto: android.content.Context? = null
    @Volatile var filiEstesi = false   // recupero dei fili anche scuri e per tutta la loro lunghezza; si imposta dall'app
    @Volatile var sfondoUniforme = false // tutto ciò che sta dietro il fuoco prende la sfocatura piena; si imposta dall'app
    @Volatile var bordo = 2          // foto originale attorno ai soggetti davanti: 2 largo, 1 stretto, 0 nessuno; si imposta dall'app
    @Volatile var rientro = 0        // di quanti pixel (di lavoro) il confine nitido rientra nei corpi pieni; 0 = come prima
    @Volatile var curva = 2.0       // curva della scala dei grigi: >1 = ciò che è vicino al fuoco sfuma meno (1 = lineare); si imposta dall'app
    private const val NOME = "depth.onnx"
    @Volatile var dettaglio = false // secondo passaggio della rete ingrandito sul soggetto; si imposta dall'app
    @Volatile var msRete = 0L       // durata dell'ultimo calcolo della rete (uno o due passaggi), in millisecondi
    private const val LATO = 518    // fisso: il modello accetta solo questa misura

    private fun file(): java.io.File {
        val c = contesto ?: throw IllegalStateException("contesto mancante")
        val f = java.io.File(c.filesDir, NOME)
        val atteso = 99373606L
        if (f.length() != atteso) {                      // prima volta: copia dagli assets
            java.io.File(c.filesDir, "midas.onnx").delete()
            val tmp = java.io.File(c.filesDir, "$NOME.tmp")
            c.assets.open(NOME).use { i -> tmp.outputStream().use { i.copyTo(it) } }
            if (!tmp.renameTo(f)) throw java.io.IOException("copia del modello non riuscita")
        }
        return f
    }

    /** img BGR 8 bit; ritorna la disparità (alta = vicino) alla stessa dimensione.
     *  Con «dettaglio» la rete gira anche sul ritaglio (metà lato) attorno a (u, v): lì ogni particolare è grande il doppio. */
    private fun disparita(img: Mat, u: Float, v: Float): FloatArray {
        val env = ai.onnxruntime.OrtEnvironment.getEnvironment()
        return ai.onnxruntime.OrtSession.SessionOptions().use { opt ->
            opt.setIntraOpNumThreads(4)
            env.createSession(file().absolutePath, opt).use { s ->
                val t0 = System.currentTimeMillis()
                val intera = passaggio(env, s, img)
                if (dettaglio) {
                    val w = img.cols(); val h = img.rows()
                    val cw = w / 2; val ch = h / 2
                    val x0 = ((u * w).toInt() - cw / 2).coerceIn(0, w - cw)
                    val y0 = ((v * h).toInt() - ch / 2).coerceIn(0, h - ch)
                    val roi = img.submat(org.opencv.core.Rect(x0, y0, cw, ch))
                    val fine = passaggio(env, s, roi)
                    roi.release()
                    innesta(intera, w, h, fine, x0, y0, cw, ch)
                }
                msRete = System.currentTimeMillis() - t0
                intera
            }
        }
    }

    private fun passaggio(env: ai.onnxruntime.OrtEnvironment, s: ai.onnxruntime.OrtSession, img: Mat): FloatArray {
        val rgb = Mat(); val small = Mat()
        Imgproc.cvtColor(img, rgb, Imgproc.COLOR_BGR2RGB)
        Imgproc.resize(rgb, small, Size(LATO.toDouble(), LATO.toDouble()), 0.0, 0.0, Imgproc.INTER_CUBIC)
        val px = ByteArray(LATO * LATO * 3); small.get(0, 0, px)
        rgb.release(); small.release()
        val media = floatArrayOf(0.485f, 0.456f, 0.406f); val dev = floatArrayOf(0.229f, 0.224f, 0.225f)
        val n = LATO * LATO
        val buf = java.nio.ByteBuffer.allocateDirect(n * 3 * 4).order(java.nio.ByteOrder.nativeOrder()).asFloatBuffer()
        for (c in 0..2) for (i in 0 until n) buf.put(((px[i * 3 + c].toInt() and 255) / 255f - media[c]) / dev[c])
        buf.rewind()
        val y = FloatArray(n)
        ai.onnxruntime.OnnxTensor.createTensor(env, buf, longArrayOf(1, 3, LATO.toLong(), LATO.toLong())).use { t ->
            s.run(mapOf(s.inputNames.first() to t)).use { r -> (r.get(0) as ai.onnxruntime.OnnxTensor).floatBuffer.get(y) }
        }
        val m = Mat(LATO, LATO, CvType.CV_32F); m.put(0, 0, y)
        val big = Mat(); Imgproc.resize(m, big, img.size(), 0.0, 0.0, Imgproc.INTER_CUBIC)
        val out = FloatArray(img.rows() * img.cols()); big.get(0, 0, out)
        m.release(); big.release()
        return out
    }

    /** La mappa del ritaglio ha scala e zero propri: si adattano a quelli della mappa intera e poi si fonde sfumando i bordi. */
    private fun innesta(intera: FloatArray, w: Int, h: Int, fine: FloatArray, x0: Int, y0: Int, cw: Int, ch: Int) {
        var a = 1.0; var b = 0.0; var limite = Double.MAX_VALUE; var accordo = 0.0
        for (giro in 0..1) {                               // il secondo giro ignora i punti in forte disaccordo
            var n = 0; var sx = 0.0; var sy = 0.0; var sxx = 0.0; var syy = 0.0; var sxy = 0.0
            for (r in 0 until ch step 3) for (c in 0 until cw step 3) {
                val x = fine[r * cw + c].toDouble(); val y = intera[(y0 + r) * w + x0 + c].toDouble()
                if (Math.abs(a * x + b - y) > limite) continue
                n++; sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y
            }
            if (n < 100) return
            val vx = sxx / n - (sx / n) * (sx / n); val vy = syy / n - (sy / n) * (sy / n)
            val cov = sxy / n - (sx / n) * (sy / n)
            if (vx <= 0.0 || vy <= 0.0) return
            a = cov / vx; b = sy / n - a * sx / n
            accordo = cov / Math.sqrt(vx * vy)
            limite = 2.0 * Math.sqrt(max(0.0, vy * (1.0 - accordo * accordo)))
        }
        if (a <= 0.0 || accordo < 0.6) return             // le due mappe non concordano: resta quella intera
        val mx = cw * 0.2f; val my = ch * 0.2f
        for (r in 0 until ch) {
            var dy = 1f
            if (y0 > 0) dy = min(dy, r / my)
            if (y0 + ch < h) dy = min(dy, (ch - 1 - r) / my)
            for (c in 0 until cw) {
                var dx = 1f
                if (x0 > 0) dx = min(dx, c / mx)
                if (x0 + cw < w) dx = min(dx, (cw - 1 - c) / mx)
                val p = dx * dx * (3 - 2 * dx) * (dy * dy * (3 - 2 * dy))
                val i = (y0 + r) * w + x0 + c
                intera[i] = intera[i] * (1 - p) + (a * fine[r * cw + c] + b).toFloat() * p
            }
        }
    }

    private fun quantile(v: FloatArray, q: Double): Float {
        val s = v.copyOf(); s.sort()
        return s[((s.size - 1) * q).toInt()]
    }

    /** img è nell'orientamento del sensore: la rete deve vederla diritta, poi la mappa si rigira. */
    /** ancore = [u, v, diottrie, mezzo lato] per ogni riquadro, coordinate del sensore; il primo è il soggetto. */
    fun mappa(img: Mat, ori: Int, ancore: FloatArray?): Mat {
        val anc = ancore?.copyOf()
        if (anc != null) for (k in 0 until anc.size / 4) {
            val u = anc[4 * k]; val v = anc[4 * k + 1]
            when (ori) {
                90 -> { anc[4 * k] = 1f - v; anc[4 * k + 1] = u }
                180 -> { anc[4 * k] = 1f - u; anc[4 * k + 1] = 1f - v }
                270 -> { anc[4 * k] = v; anc[4 * k + 1] = 1f - u }
            }
        }
        val giro = when (ori) { 90 -> Core.ROTATE_90_CLOCKWISE; 180 -> Core.ROTATE_180; 270 -> Core.ROTATE_90_COUNTERCLOCKWISE; else -> -1 }
        if (giro < 0) return mappaDiritta(img, anc)
        val diritta = Mat(); Core.rotate(img, diritta, giro)
        val m = mappaDiritta(diritta, anc); diritta.release()
        val indietro = when (ori) { 90 -> Core.ROTATE_90_COUNTERCLOCKWISE; 270 -> Core.ROTATE_90_CLOCKWISE; else -> Core.ROTATE_180 }
        val out = Mat(); Core.rotate(m, out, indietro); m.release()
        return out
    }

    private fun mappaDiritta(img: Mat, anc: FloatArray?): Mat {
        val d = disparita(img, anc?.getOrNull(0) ?: 0.5f, anc?.getOrNull(1) ?: 0.45f)
        val w = img.cols(); val h = img.rows(); val n = w * h
        val lo = quantile(d, 0.01); val scala = max(1e-6, (quantile(d, 0.99) - lo).toDouble()).toFloat()
        for (i in 0 until n) d[i] = ((d[i] - lo) / scala).coerceIn(0f, 1f)
        val out = Mat()
        scoped {
            val gr = mat(); Imgproc.cvtColor(img, gr, Imgproc.COLOR_BGR2GRAY)
            // piano di fuoco: distanza tipica dei punti più nitidi, con preferenza per il centro
            val gf = mat(); gr.convertTo(gf, CvType.CV_32F)
            val q = mat(); blur(gf, q, 0.8)
            val l = mat(); Imgproc.Laplacian(q, l, CvType.CV_32F, 3); Core.absdiff(l, Scalar(0.0), l)
            val sh = mat(); blur(l, sh, 4.0)
            val peso = FloatArray(n); sh.get(0, 0, peso)
            for (i in 0 until n) {
                val dx = (i % w - w / 2.0) / (w / 3.0); val dy = (i / w - h * 0.45) / (h * 0.32)
                peso[i] *= Math.exp(-(dx * dx + dy * dy)).toFloat()
            }
            val soglia = quantile(peso, 0.96)
            val nitidi = d.filterIndexed { i, _ -> peso[i] > soglia }.toFloatArray()
            var f0 = quantile(if (nitidi.isEmpty()) d else nitidi, 0.5)
            // Con poco primo piano i contorni della stanza "votano" più del soggetto e il fuoco finisce nel fondo.
            // Solo in quel caso: contano i punti nitidi più vicini (75°), leggendo sui contorni il lato vicino
            if (f0 < 0.4f && nitidi.isNotEmpty()) {
                val dm = mat(); dm.create(h, w, CvType.CV_32F); dm.put(0, 0, d)
                Imgproc.dilate(dm, dm, track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(13.0, 13.0))))
                val largo = FloatArray(n); dm.get(0, 0, largo)
                f0 = max(f0, quantile(largo.filterIndexed { i, _ -> peso[i] > soglia }.toFloatArray(), 0.75))
            }
            // RIQUADRI: il fuoco è quello del primo riquadro (il soggetto), non più indovinato
            val misure = ArrayList<Pair<Float, Float>>()              // (diottrie, valore della rete)
            if (anc != null) {
                val nit = FloatArray(n); sh.get(0, 0, nit)
                for (k in 0 until anc.size / 4) {
                    val cx = (anc[4 * k] * w).toInt(); val cy = (anc[4 * k + 1] * h).toInt()
                    val mx = max(8, (anc[4 * k + 3] * w).toInt()); val my = max(8, (anc[4 * k + 3] * h).toInt())
                    val idx = ArrayList<Int>()
                    for (y in max(0, cy - my) until minOf(h, cy + my)) for (x in max(0, cx - mx) until minOf(w, cx + mx)) idx.add(y * w + x)
                    if (idx.size < 50) continue
                    val soglia2 = quantile(FloatArray(idx.size) { nit[idx[it]] }, 0.85)       // i punti nitidi del riquadro
                    val scelti = idx.filter { nit[it] >= soglia2 }
                    misure.add(Pair(anc[4 * k + 2], quantile(FloatArray(scelti.size) { d[scelti[it]] }, 0.5)))
                }
                if (misure.isNotEmpty()) f0 = misure[0].second
            }
            var r = max(0.05, (f0 - quantile(d, 0.03)).toDouble()).toFloat()
            // con due o più distanze diverse si sa dove sta "un metro": da lì in poi la sfocatura è piena
            if (misure.size >= 2 && misure[0].first >= 2f) {
                val xm = misure.map { it.first }.average(); val ym = misure.map { it.second.toDouble() }.average()
                val sxx = misure.sumOf { (it.first - xm) * (it.first - xm) }
                val apertura = misure.maxOf { it.first } - misure.minOf { it.first }
                if (apertura >= 1f && sxx > 0.0) {
                    val a = misure.sumOf { (it.first - xm) * (it.second - ym) } / sxx
                    val b = ym - a * xm
                    val coerenti = misure.all { Math.abs(a * it.first + b - it.second) < 0.15 }
                    if (a > 0.0 && coerenti) r = max(0.05f, minOf(r, f0 - (a + b).toFloat()))
                }
            }
            val crudo = FloatArray(n) { ((f0 - d[it] - 0.08f * r) / (0.92f * r)).coerceIn(0f, 1f) }   // 0 nitido, 1 sfocato
            val cm = mat(); cm.create(h, w, CvType.CV_32F); cm.put(0, 0, crudo)
            val lev = mat(); blur(cm, lev, 2.0); Core.min(lev, cm, lev)
            // fili sottili chiari collegati al soggetto: la rete (518 px) non li vede, si recuperano dalla foto
            val ell7 = track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(7.0, 7.0)))
            val ell5 = track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(5.0, 5.0)))
            val ell3 = track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(3.0, 3.0)))
            val th = mat(); Imgproc.morphologyEx(gr, th, Imgproc.MORPH_TOPHAT, ell7)
            val fili = mat(); Imgproc.threshold(th, fili, 22.0, 255.0, Imgproc.THRESH_BINARY)
            if (filiEstesi) {                                  // anche le linee scure (zampe, antenne), con soglia più bassa
                val bh = mat(); Imgproc.morphologyEx(gr, bh, Imgproc.MORPH_BLACKHAT, ell7)
                val scuri = mat(); Imgproc.threshold(bh, scuri, 14.0, 255.0, Imgproc.THRESH_BINARY)
                Core.bitwise_or(fili, scuri, fili)
            }
            val lv = FloatArray(n); lev.get(0, 0, lv)
            val vicino = mat(); vicino.create(h, w, CvType.CV_8U)
            vicino.put(0, 0, ByteArray(n) { if (d[it] > f0 - 0.12f) -1 else 0 })
            Imgproc.dilate(vicino, vicino, ell3)
            val netto = mat(); netto.create(h, w, CvType.CV_8U)
            netto.put(0, 0, ByteArray(n) { if (lv[it] < 0.075f) -1 else 0 })
            val seme = mat(); Core.bitwise_and(netto, vicino, seme)
            val ammessi = mat(); Core.bitwise_or(fili, seme, ammessi)
            val cresce = mat(); seme.copyTo(cresce)
            val passi = if (filiEstesi) 600 else 60          // ogni passo allunga il filo di circa 2 px
            var presiPrima = 0
            for (i in 0 until passi) {
                Imgproc.dilate(cresce, cresce, ell5); Core.bitwise_and(cresce, ammessi, cresce)
                if (i % 10 == 9) {                              // ci si ferma quando non cresce più
                    val ora = Core.countNonZero(cresce)
                    if (ora == presiPrima) break
                    presiPrima = ora
                }
            }
            val presi = mat(); Core.bitwise_and(cresce, fili, presi)
            Imgproc.dilate(presi, presi, ell3)
            val pf = mat(); presi.convertTo(pf, CvType.CV_32F, 1.0 / 255.0, 0.0)
            val prot = mat(); blur(pf, prot, 0.8)
            prot.convertTo(prot, CvType.CV_32F, -1.3, 1.0); clip(prot, 0.0, 1.0)      // 1 - protezione
            if (sfondoUniforme) {                             // dietro il fuoco tutto uguale: fino a 0.05 nitido, da 0.25 sfocatura piena
                lev.convertTo(lev, CvType.CV_32F, 5.0, -0.25); clip(lev, 0.0, 1.0)
            } else {
                Core.pow(lev, curva, lev)                     // scala dei grigi: i livelli intermedi si avvicinano al nitido
            }
            val senza = mat(); lev.convertTo(senza, CvType.CV_32F, -1.0, 1.0)         // serve al pennello Fili per ripulire
            Core.multiply(lev, prot, lev)
            val con = mat(); lev.convertTo(con, CvType.CV_32F, -1.0, 1.0)             // bianco = nitido
            // davanti al fuoco: 0 = sul piano di fuoco, 1 = molto vicino. La fascia sfumata del bordo appartiene
            // all'oggetto e prende la sua stessa sfocatura, così il bordo non diventa mai più netto dell'originale
            val rf = max(0.05, (quantile(d, 0.98) - f0).toDouble()).toFloat()
            val crudoF = FloatArray(n) { ((d[it] - f0 - 0.15f * rf) / (0.6f * rf)).coerceIn(0f, 1f) }
            val fm = mat(); fm.create(h, w, CvType.CV_32F); fm.put(0, 0, crudoF)
            val ogg = mat(); Imgproc.threshold(fm, ogg, 0.25, 1.0, Imgproc.THRESH_BINARY)
            if (bordo == 0) ogg.setTo(Scalar(0.0))
            else {
                val lato = if (bordo == 1) 3.0 else 13.0
                Imgproc.dilate(ogg, ogg, track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(lato, lato))))
                blur(ogg, ogg, if (bordo == 1) 1.5 else 5.0)
            }
            // Rientro: nei corpi pieni il confine nitido arretra di qualche pixel, così accanto al bordo si vede solo sfocato.
            // Il quarto canale è la sagoma intera: i suoi colori non devono entrare nello sfondo sfocato. I fili non c'entrano.
            val sagoma = track(Mat.zeros(h, w, CvType.CV_32F))
            if (rientro > 0) {
                fun disco(lato: Int) = track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(lato.toDouble(), lato.toDouble())))
                val pieni = mat(); Imgproc.threshold(con, pieni, 0.6, 1.0, Imgproc.THRESH_BINARY)
                Imgproc.morphologyEx(pieni, pieni, Imgproc.MORPH_OPEN, disco(25))
                val zona = mat(); Imgproc.dilate(pieni, zona, disco(2 * rientro + 9)); blur(zona, zona, 2.0)
                for (m in listOf(con, senza)) {
                    val r = mat(); Imgproc.erode(m, r, disco(2 * rientro + 1))
                    Core.subtract(r, m, r); Core.multiply(r, zona, r); Core.add(m, r, m)
                }
                Imgproc.dilate(pieni, sagoma, disco(5))
                ogg.setTo(Scalar(0.0))                              // la foto originale attorno annullerebbe il rientro
            }
            Core.merge(listOf(con, senza, ogg, sagoma), out)
        }
        return out
    }
}



class BokehJob(private val focusJpeg: ByteArray, private val bgJpeg: ByteArray) {
    var failReason = ""
        private set
    private var pf: Mat? = null
    private var pb: Mat? = null
    private var wPrev = DoubleArray(6)
    var ancore: FloatArray? = null                        // riquadri con distanza presi allo scatto
    var orientamento = 0                                  // rotazione (gradi) che rende diritta la foto
    private var autoSenza: Mat? = null                    // la stessa senza il recupero dei fili
    private var autoBordo: Mat? = null
    private var autoSagoma: Mat? = null                   // corpi pieni (col Rientro attivo): non colorano lo sfondo
    private var auto: Mat? = null                         // mappa stimata all'apertura
    private var imgWork: Mat? = null                      // foto a fuoco allineata, alla risoluzione della mappa
    private var sbFrac = 0.006
    private var comp: Composer? = null

    /** Sfocatura gaussiana aggiuntiva (frazione del lato lungo) per la posizione b del cursore.
     *  Ampiezza FISSA, indipendente da quanto la seconda foto risulti sfocata: così il cursore ha sempre un effetto visibile. */
    /** Cursore M0 (0..1) -> sigma di sfumatura del contorno del soggetto (px di lavoro). Quadratico: più fine vicino a 0. */
    private fun edge0Sigma(v: Double): Double = 1.0 + EDGE0_MAX * v * v


    // Cache delle 6 maschere dei livelli: dopo un nuovo tratto si applica solo quel tratto, non si rifanno tutti da capo.
    @Volatile var ringCount = -1                      // luci rilevate nell'ultima anteprima con gli anelli
    private val lvView = LvCache()                    // maschere per livello a bordo quasi netto: la sfumatura M si aggiunge dopo (ammorbidisci)

    /** Stima automatica più i tratti del pennello. Copia: chi la riceve la rilascia. */
    private fun makeAssign(strokes: List<FloatArray>?): Mat {
        val cache = lvView
        val base = auto ?: throw IllegalStateException("mappa mancante")
        val st = strokes.orEmpty()
        var cur = cache.mappa
        if (cur == null || cache.applied.size > st.size || !cache.applied.indices.all { cache.applied[it] === st[it] }) {
            cur?.release()
            cur = base.clone(); cache.mappa = cur; cache.applied.clear()
        }
        val m = cur!!
        for (i in cache.applied.size until st.size) { applicaTratto(m, st[i], STROKE_SOFT); cache.applied.add(st[i]) }
        return m.clone()
    }

    /** Profondità -> scena continua 0 (nitido) .. 4 (massima sfocatura), con il bordo ammorbidito da M. */
    private fun ammorbidisci(mappa: Mat, lm: DoubleArray): Lv {
        val lev = Mat(); mappa.convertTo(lev, CvType.CV_32F, -4.0, 4.0)
        val tot = edge0Sigma(lm[2].coerceIn(0.0, 1.0))
        val scene = Mat(); blurWide(lev, scene, Math.sqrt(max(0.0, tot * tot - 1.0))); clip(scene, 0.0, 4.0)
        lev.release()
        val bg1 = Mat(); scene.copyTo(bg1); clip(bg1, 0.0, 1.0)
        return Lv(bg1, scene, null, null, null, null, null)
    }



    /** v = a*tone + (1-a)*v */
    private fun mescola(v: Mat, a: Mat, tone: Double) {
        scoped {
            val d = mat(); v.convertTo(d, CvType.CV_32F, -1.0, tone)
            Core.multiply(d, a, d); Core.add(v, d, v)
        }
    }





    /**
     * Passata del pennello Fili [900, raggio, punti...]: nella fascia si annulla il recupero automatico (che può aver
     * lasciato nitidi pezzi di sfondo). Il filo viene poi ridisegnato da solo sopra il risultato.
     */
    private fun ripulisciFascia(depth: Mat, st: FloatArray) {
        val senza = autoSenza ?: return
        if (st.size < 6) return
        scoped {
            val w = depth.cols(); val h = depth.rows()
            val raggio = Math.round(st[1] * max(w, h)).coerceIn(5, 24)
            val linea = track(MatOfPoint(*Array((st.size - 2) / 2) { Point(st[2 + 2 * it].toDouble() * w, st[3 + 2 * it].toDouble() * h) }))
            val m = track(Mat.zeros(h, w, CvType.CV_8U))
            Imgproc.polylines(m, listOf(linea), false, Scalar(255.0), 2 * raggio + 3, Imgproc.LINE_AA)
            val f = mat(); m.convertTo(f, CvType.CV_32F, 1.0 / 255.0, 0.0)
            blur(f, f, 1.5)
            val basso = mat(); Core.min(depth, senza, basso)               // ciò che è dipinto di nero resta
            val d = mat(); Core.subtract(basso, depth, d)
            Core.multiply(d, f, d); Core.add(depth, d, depth)
        }
    }

    private var barriere: Mat? = null                     // fili e contorni nitidi della foto a fuoco (1 = barriera)
    private var nuclei: Mat? = null                       // solo il corpo dei fili (255), da non toccare mai

    private fun preparaBarriere(img: Mat) {
        if (barriere != null) return
        scoped {
            val gr = mat(); Imgproc.cvtColor(img, gr, Imgproc.COLOR_BGR2GRAY)
            val k7 = track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(7.0, 7.0)))
            val k3 = track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(3.0, 3.0)))
            val chiari = mat(); Imgproc.morphologyEx(gr, chiari, Imgproc.MORPH_TOPHAT, k7)
            Imgproc.threshold(chiari, chiari, 22.0, 255.0, Imgproc.THRESH_BINARY)
            val scuri = mat(); Imgproc.morphologyEx(gr, scuri, Imgproc.MORPH_BLACKHAT, k7)
            Imgproc.threshold(scuri, scuri, 14.0, 255.0, Imgproc.THRESH_BINARY)
            Core.bitwise_or(chiari, scuri, chiari)
            val contorni = mat(); Imgproc.Canny(gr, contorni, 50.0, 120.0)     // nello sfondo sfocato quasi non ce ne sono
            val tutti = mat(); Core.bitwise_or(chiari, contorni, tutti)
            Imgproc.dilate(tutti, tutti, k3)
            nuclei = Mat().also { chiari.copyTo(it) }
            barriere = Mat().also { Imgproc.threshold(tutti, it, 0.0, 1.0, Imgproc.THRESH_BINARY) }
        }
    }

    /**
     * La zona (0..1) riempita dal tocco [903, uOrigine, vOrigine, u, v]: si allarga dal punto toccato finché non
     * incontra un filo o un contorno nitido, e comunque non oltre un quarto del lato lungo.
     */
    private fun zonaCopia(w: Int, h: Int, st: FloatArray): Mat? {
        preparaBarriere(imgWork ?: return null)
        val b = barriere ?: return null
        val nu = nuclei ?: return null
        if (b.cols() != w || b.rows() != h || st.size < 5) return null
        var x = (st[3] * w).toInt().coerceIn(0, w - 1); var y = (st[4] * h).toInt().coerceIn(0, h - 1)
        val zona = Mat(h, w, CvType.CV_32F, Scalar(0.0))
        scoped {
            val muro = mat(); b.copyTo(muro)
            val fuori = track(Mat(h, w, CvType.CV_8U, Scalar(1.0)))
            Imgproc.circle(fuori, Point(x.toDouble(), y.toDouble()), max(w, h) / 4, Scalar(0.0), -1)
            Core.max(muro, fuori, muro)
            val px = ByteArray(1)
            var libero = false
            cerca@ for (r in 0..12) for (dy in -r..r) for (dx in -r..r) {   // tocco su un filo: il punto libero più vicino
                val qx = (x + dx).coerceIn(0, w - 1); val qy = (y + dy).coerceIn(0, h - 1)
                muro.get(qy, qx, px)
                if (px[0].toInt() == 0) { x = qx; y = qy; libero = true; break@cerca }
            }
            if (libero) {
                val mask = mat(); Core.copyMakeBorder(muro, mask, 1, 1, 1, 1, Core.BORDER_CONSTANT, Scalar(1.0))
                val base = track(Mat.zeros(h, w, CvType.CV_8U))
                Imgproc.floodFill(base, mask, Point(x.toDouble(), y.toDouble()), Scalar(0.0), Rect(), Scalar(0.0), Scalar(0.0),
                    4 or Imgproc.FLOODFILL_MASK_ONLY or (255 shl 8))
                val dentro = track(mask.submat(Rect(1, 1, w, h)))
                val reg = mat(); Imgproc.threshold(dentro, reg, 128.0, 255.0, Imgproc.THRESH_BINARY)
                Imgproc.dilate(reg, reg, track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(5.0, 5.0))))
                val noFili = mat(); Core.bitwise_not(nu, noFili)
                Core.bitwise_and(reg, noFili, reg)                  // si arriva fino al filo, senza toccarlo
                val f = mat(); reg.convertTo(f, CvType.CV_32F, 1.0 / 255.0, 0.0)
                blur(f, zona, 0.8)
            }
        }
        return zona
    }

    /** La sfocatura nel punto di origine (st[1], st[2]): mediana di 5x5 pixel. */
    private fun campione(depth: Mat, st: FloatArray): Double {
        val w = depth.cols(); val h = depth.rows()
        val ox = (st[1] * w).toInt().coerceIn(2, w - 3); val oy = (st[2] * h).toInt().coerceIn(2, h - 3)
        val v = FloatArray(1); val campioni = FloatArray(25)
        var i = 0
        for (dy in -2..2) for (dx in -2..2) { depth.get(oy + dy, ox + dx, v); campioni[i++] = v[0] }
        campioni.sort()
        return campioni[12].toDouble()
    }

    /** L'area (0..1) racchiusa dal contorno tracciato a mano [905, uOrigine, vOrigine, punti...]. */
    private fun zonaContorno(w: Int, h: Int, st: FloatArray): Mat? {
        if (st.size < 9) return null
        val punti = Array((st.size - 3) / 2) { Point(st[3 + it * 2].toDouble() * w, st[4 + it * 2].toDouble() * h) }
        val zona = Mat(h, w, CvType.CV_32F, Scalar(0.0))
        val poli = org.opencv.core.MatOfPoint(*punti)
        Imgproc.fillPoly(zona, listOf(poli), Scalar(1.0))
        poli.release()
        blur(zona, zona, 0.8)
        return zona
    }

    /** Il bordo lo decide la mano: nessun riempimento automatico, dentro il contorno si copia la sfocatura di origine. */
    private fun copiaContorno(depth: Mat, st: FloatArray) {
        val zona = zonaContorno(depth.cols(), depth.rows(), st) ?: return
        mescola(depth, zona, campione(depth, st))
        zona.release()
    }

    /** Contagocce: la zona toccata prende la sfocatura del punto di origine. */
    private fun copiaSfocatura(depth: Mat, st: FloatArray) {
        if (st.size < 5) return
        val w = depth.cols(); val h = depth.rows()
        val zona = zonaCopia(w, h, st) ?: return
        mescola(depth, zona, campione(depth, st))
        zona.release()
    }

    /** La fascia (8 bit, 255 = dentro) percorsa da una passata Alone [904, raggio, punti...]; un tocco è un disco. */
    private fun fasciaAlone(w: Int, h: Int, st: FloatArray): Pair<Mat, Int> {
        val raggio = Math.round(st[1] * max(w, h)).coerceIn(6, 30)
        val m = Mat.zeros(h, w, CvType.CV_8U)
        var prima: Point? = null
        var i = 2
        while (i + 1 < st.size) {
            val p = Point(st[i].toDouble() * w, st[i + 1].toDouble() * h)
            Imgproc.circle(m, p, raggio, Scalar(255.0), -1)
            prima?.let { Imgproc.line(m, it, p, Scalar(255.0), 2 * raggio) }
            prima = p; i += 2
        }
        return Pair(m, raggio)
    }

    /** Passata Alone lungo il bordo di un corpo: contorno agganciato alla foto. */
    private class Aggancio(val dentro: Mat, val peso: Mat)     // 8 bit: lato del soggetto; 32F: dove vale la correzione

    /**
     * Se ai due lati della passata la mappa è molto diversa (soggetto da una parte, sfondo dall'altra), cerca vicino
     * al percorso del dito il salto di colore più netto e continuo. Altrimenti (un filo, o un colpetto) ritorna null.
     */
    private fun agganciaBordo(depth: Mat, img: Mat, st: FloatArray, raggio: Int): Aggancio? {
        val w = depth.cols(); val h = depth.rows()
        // percorso ricampionato ogni 4 pixel
        val px = ArrayList<Float>(); val py = ArrayList<Float>()
        var i = 2
        while (i + 3 < st.size) {
            val ax = st[i] * w; val ay = st[i + 1] * h; val bx = st[i + 2] * w; val by = st[i + 3] * h
            val passi = max(1, (Math.hypot((bx - ax).toDouble(), (by - ay).toDouble()) / 4).toInt())
            for (q in 0 until passi) { px.add(ax + (bx - ax) * q / passi); py.add(ay + (by - ay) * q / passi) }
            i += 2
        }
        val n = px.size
        if (n < 10) return null
        val nx = FloatArray(n); val ny = FloatArray(n)
        for (s in 0 until n) {
            val s0 = max(0, s - 4); val s1 = min(n - 1, s + 4)
            val tx = px[s1] - px[s0]; val ty = py[s1] - py[s0]
            val len = max(1e-3f, Math.hypot(tx.toDouble(), ty.toDouble()).toFloat())
            nx[s] = -ty / len; ny[s] = tx / len
        }
        // da che parte sta il soggetto
        val d = FloatArray(w * h); depth.get(0, 0, d)
        fun indice(x: Float, y: Float) = Math.round(y).coerceIn(0, h - 1) * w + Math.round(x).coerceIn(0, w - 1)
        var diff = 0.0
        for (s in 0 until n) for (o in raggio / 2..raggio)
            diff += d[indice(px[s] + nx[s] * o, py[s] + ny[s] * o)] - d[indice(px[s] - nx[s] * o, py[s] - ny[s] * o)]
        diff /= n * (raggio - raggio / 2 + 1)
        if (Math.abs(diff) < 0.35) return null
        if (diff < 0) for (s in 0 until n) { nx[s] = -nx[s]; ny[s] = -ny[s] }
        // forza del salto di colore attraverso la passata
        val gx = FloatArray(w * h * 3); val gy = FloatArray(w * h * 3)
        scoped {
            val lab = mat(); Imgproc.cvtColor(img, lab, Imgproc.COLOR_BGR2Lab)
            val f = mat(); lab.convertTo(f, CvType.CV_32FC3)
            blur(f, f, 1.2)
            val sx = mat(); Imgproc.Sobel(f, sx, CvType.CV_32F, 1, 0); sx.get(0, 0, gx)
            val sy = mat(); Imgproc.Sobel(f, sy, CvType.CV_32F, 0, 1); sy.get(0, 0, gy)
        }
        val k = 2 * raggio + 1
        val forza = Array(n) { FloatArray(k) }
        for (s in 0 until n) for (j in 0 until k) {
            val q = indice(px[s] + nx[s] * (j - raggio), py[s] + ny[s] * (j - raggio)) * 3
            var somma = 0f
            for (c in 0..2) { val v = gx[q + c] * nx[s] + gy[q + c] * ny[s]; somma += v * v }
            forza[s][j] = Math.sqrt(somma.toDouble()).toFloat()
        }
        val massimi = FloatArray(n) { forza[it].maxOrNull() ?: 0f }.also { it.sort() }
        val rif = max(1f, massimi[(n * 0.6).toInt()])
        // il percorso continuo che raccoglie più bordo (programmazione dinamica, scarto massimo 4 pixel per passo)
        var costo = FloatArray(k) { -min(forza[0][it] / rif, 1f) }
        val da = Array(n) { IntArray(k) }
        for (s in 1 until n) {
            val nuovo = FloatArray(k)
            for (j in 0 until k) {
                var best = Float.MAX_VALUE; var bj = j
                for (q in max(0, j - 4)..min(k - 1, j + 4)) {
                    val c = costo[q] + Math.abs(j - q) * 0.12f
                    if (c < best) { best = c; bj = q }
                }
                nuovo[j] = best - min(forza[s][j] / rif, 1f); da[s][j] = bj
            }
            costo = nuovo
        }
        var j = 0
        for (q in 1 until k) if (costo[q] < costo[j]) j = q
        val lx = DoubleArray(n); val ly = DoubleArray(n)
        for (s in n - 1 downTo 0) {
            lx[s] = (px[s] + nx[s] * (j - raggio)).toDouble(); ly[s] = (py[s] + ny[s] * (j - raggio)).toDouble()
            j = da[s][j]
        }
        // lato del soggetto: fra il bordo trovato e una sua copia spostata all'interno
        val dentro = Mat.zeros(h, w, CvType.CV_8U)
        for (s in 0 until n - 1) {
            val quad = org.opencv.core.MatOfPoint(
                Point(lx[s], ly[s]), Point(lx[s + 1], ly[s + 1]),
                Point(lx[s + 1] + nx[s + 1] * 2.0 * raggio, ly[s + 1] + ny[s + 1] * 2.0 * raggio),
                Point(lx[s] + nx[s] * 2.0 * raggio, ly[s] + ny[s] * 2.0 * raggio))
            Imgproc.fillConvexPoly(dentro, quad, Scalar(255.0))
            quad.release()
        }
        // la correzione si raccorda alle estremità della passata
        val peso = Mat.zeros(h, w, CvType.CV_32F)
        val rampa = FloatArray(n) { min(1f, min(it, n - 1 - it) / 12f) }
        for (s in (0 until n).sortedBy { rampa[it] })
            Imgproc.circle(peso, Point(px[s].toDouble(), py[s].toDouble()), raggio + 6, Scalar(rampa[s].toDouble()), -1)
        blur(peso, peso, 5.0)
        return Aggancio(dentro, peso)
    }

    /**
     * Passata Alone. Lungo un filo: lo sfondo nella fascia prende la sfocatura che c'è appena fuori e le linee sottili
     * restano nitide. Lungo il bordo di un corpo: il contorno si aggancia alla foto; dentro resta nitido, fuori sfocato.
     */
    private fun togliAlone(depth: Mat, st: FloatArray) {
        if (st.size < 4) return
        val img = imgWork ?: return
        preparaBarriere(img)
        val muro = barriere ?: return
        val w = depth.cols(); val h = depth.rows()
        if (muro.cols() != w || muro.rows() != h) return
        val (fascia, raggio) = fasciaAlone(w, h, st)
        val bordoCorpo = agganciaBordo(depth, img, st, raggio)
        scoped {
            track(fascia)
            val k3 = track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(3.0, 3.0)))
            // peso dei campioni: solo sfondo fuori dalla fascia, lontano da fili, contorni e zone nitide
            val larga = mat(); Imgproc.dilate(fascia, larga, k3)
            val peso = mat(); larga.convertTo(peso, CvType.CV_32F, -1.0 / 255.0, 1.0)
            val libero = mat(); muro.convertTo(libero, CvType.CV_32F, -1.0, 1.0)
            Core.multiply(peso, libero, peso)
            val sfocato = mat(); Imgproc.threshold(depth, sfocato, 0.9, 1.0, Imgproc.THRESH_BINARY_INV)
            Core.multiply(peso, sfocato, peso)
            val somma = mat(); Core.multiply(depth, peso, somma)
            val sg = raggio * 1.2
            blur(somma, somma, sg)
            val den = mat(); blur(peso, den, sg)
            val valido = mat(); Imgproc.threshold(den, valido, 0.02, 1.0, Imgproc.THRESH_BINARY)
            Core.add(den, Scalar(1e-6), den)
            val attorno = mat(); Core.divide(somma, den, attorno)
            val nuovo = mat(); Core.min(depth, attorno, nuovo)
            // dove non c'è sfondo da campionare si lascia com'è
            val manca = mat(); Core.subtract(depth, nuovo, manca)
            Core.multiply(manca, valido, manca)
            Core.subtract(depth, manca, nuovo)
            val f = mat()
            if (bordoCorpo == null) {
                fascia.convertTo(f, CvType.CV_32F, 1.0 / 255.0, 0.0)
                blur(f, f, 2.0)
            } else {
                track(bordoCorpo.dentro); track(bordoCorpo.peso)
                bordoCorpo.peso.copyTo(f)
                val a = mat(); bordoCorpo.dentro.convertTo(a, CvType.CV_32F, 1.0 / 255.0, 0.0)
                blur(a, a, 1.0)
                mescola(nuovo, a, 1.0)
            }
            val d = mat(); Core.subtract(nuovo, depth, d)
            Core.multiply(d, f, d); Core.add(depth, d, depth)
            // i fili dentro la fascia restano nitidi; qui le soglie sono più basse, per non consumare i tratti tenui
            val gr = mat(); Imgproc.cvtColor(img, gr, Imgproc.COLOR_BGR2GRAY)
            val k7 = track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(7.0, 7.0)))
            val chiari = mat(); Imgproc.morphologyEx(gr, chiari, Imgproc.MORPH_TOPHAT, k7)
            Imgproc.threshold(chiari, chiari, 15.0, 255.0, Imgproc.THRESH_BINARY)
            val scuri = mat(); Imgproc.morphologyEx(gr, scuri, Imgproc.MORPH_BLACKHAT, k7)
            Imgproc.threshold(scuri, scuri, 10.0, 255.0, Imgproc.THRESH_BINARY)
            val fili = mat(); Core.bitwise_or(chiari, scuri, fili)
            Core.bitwise_and(fili, fascia, fili)
            Imgproc.dilate(fili, fili, k3)
            val linee = mat(); fili.convertTo(linee, CvType.CV_32F, 1.0 / 255.0, 0.0)
            blur(linee, linee, 0.8)
            if (bordoCorpo != null) {                              // sul bordo di un corpo: solo linee nel lato soggetto
                val lato = mat(); bordoCorpo.dentro.convertTo(lato, CvType.CV_32F, 1.0 / 255.0, 0.0)
                Core.multiply(linee, lato, linee)
            }
            mescola(depth, linee, 1.0)
        }
    }

    /** Pennello [502, raggio, tono, morbidezza, punti...]. I codici 410/411 (luci) non toccano la mappa. */
    private fun applicaTratto(depth: Mat, st: FloatArray, sg: Double) {
        if (st[0].toInt() == 900) { ripulisciFascia(depth, st); return }
        if (st[0].toInt() == 903) { copiaSfocatura(depth, st); return }
        if (st[0].toInt() == 904) { togliAlone(depth, st); return }
        if (st[0].toInt() == 905) { copiaContorno(depth, st); return }
        if (st[0].toInt() != 502 || st.size < 6) return
        scoped {
            val a = track(Mat.zeros(depth.rows(), depth.cols(), CvType.CV_32F))
            val rad = st[1] * max(depth.cols(), depth.rows()).toDouble()
            stamp(a, st, 4, st[1], sg + st[3] * 0.6 * rad, 1.0)
            mescola(depth, a, st[2].toDouble())
        }
    }



    /** Dipinge un tratto su dst portandolo verso 'value'. I punti partono da st[first]; sg sfuma il bordo. */
    private fun stamp(dst: Mat, st: FloatArray, first: Int, radFrac: Float, sg: Double, value: Double) {
        val margin = (3 * sg).toInt() + 2
        val wpx = dst.cols(); val hpx = dst.rows()
        val rad = max(1.0, radFrac.toDouble() * max(wpx, hpx))
        val th = max(1, (2 * rad).roundToInt())
        var x0 = Double.MAX_VALUE; var y0 = Double.MAX_VALUE; var x1 = -Double.MAX_VALUE; var y1 = -Double.MAX_VALUE
        var k = first
        while (k + 1 < st.size) {
            val px = st[k].toDouble() * wpx; val py = st[k + 1].toDouble() * hpx
            x0 = minOf(x0, px); x1 = maxOf(x1, px); y0 = minOf(y0, py); y1 = maxOf(y1, py)
            k += 2
        }
        val rx0 = max(0, (x0 - rad).toInt() - margin); val ry0 = max(0, (y0 - rad).toInt() - margin)
        val rx1 = minOf(wpx, (x1 + rad).toInt() + margin + 1); val ry1 = minOf(hpx, (y1 + rad).toInt() + margin + 1)
        if (rx1 <= rx0 || ry1 <= ry0) return
        scoped {
            val sub = track(dst.submat(Rect(rx0, ry0, rx1 - rx0, ry1 - ry0)))   // vista su dst: le operazioni scrivono in dst
            val m = track(Mat.zeros(sub.rows(), sub.cols(), CvType.CV_32F))
            var prev: Point? = null
            var i = first
            while (i + 1 < st.size) {
                val p = Point(st[i].toDouble() * wpx - rx0, st[i + 1].toDouble() * hpx - ry0)
                Imgproc.circle(m, p, rad.roundToInt(), Scalar(1.0), -1)
                if (prev != null) Imgproc.line(m, prev, p, Scalar(1.0), th)
                prev = p; i += 2
            }
            // col pennello piccolo la sfumatura si riduce, altrimenti il segno resterebbe sbiadito
            val mb = mat(); blur(m, mb, minOf(sg, max(0.7, rad * 0.6)))
            val inv = mat(); mb.convertTo(inv, CvType.CV_32F, -1.0, 1.0)        // 1 - m
            Core.multiply(sub, inv, sub)                                         // dst * (1 - m)
            if (value > 0.0) {
                val v = mat(); mb.convertTo(v, CvType.CV_32F, value, 0.0)
                Core.add(sub, v, sub)                                            // ... + value * m
            }
        }
    }

    /** Il cursore B (lvB[6]) dà la sfocatura del nero; i 4 gradini intermedi crescono con (n/4)^1.5. */
    private fun sigmasLow(lvB: DoubleArray): DoubleArray {
        val top = extraFrac(lvB[6]) * LOW
        return DoubleArray(7) { if (it <= 2) 0.0 else top * Math.pow((it - 2) / 4.0, 1.5) }
    }

    private fun extraFrac(b: Double): Double {
        val c = b.coerceIn(0.0, 1.0)
        return if (c <= 0.0) 0.0 else B_MAX_FRAC * Math.pow(c, B_CURVE)
    }

    /** Messaggio del secchiello andato a vuoto (l'Activity lo mostra e lo azzera). */
    @Volatile var fillNote = ""

    /** Dati per capire cosa è successo (mostrati dall'app a fine elaborazione). */
    var diag = ""
        private set

    private fun bounds(b: ByteArray): Pair<Int, Int> {
        val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(b, 0, b.size, o)
        return Pair(o.outWidth, o.outHeight)
    }

    private fun decode(bytes: ByteArray, reduce: Int): Mat {
        val buf = Mat(1, bytes.size, CvType.CV_8UC1); buf.put(0, 0, bytes)
        val red = when (reduce) {
            2 -> Imgcodecs.IMREAD_REDUCED_COLOR_2
            4 -> Imgcodecs.IMREAD_REDUCED_COLOR_4
            8 -> Imgcodecs.IMREAD_REDUCED_COLOR_8
            else -> Imgcodecs.IMREAD_COLOR
        }
        // IGNORE_ORIENTATION: i pixel restano nell'orientamento del sensore, coerente con l'EXIF che copieremo
        val m = Imgcodecs.imdecode(buf, red or Imgcodecs.IMREAD_IGNORE_ORIENTATION)
        buf.release()
        return m
    }

    /** Parte lenta, da fare una volta subito dopo i due scatti. Ritorna false (e failReason) se non si può procedere. */
    fun prepare(): Boolean {
        try {
            val (fw0, fh0) = bounds(focusJpeg); val (bw0, bh0) = bounds(bgJpeg)
            if (fw0 <= 0 || fw0 != bw0 || fh0 != bh0) { failReason = "le due foto hanno dimensioni diverse"; return false }
            val lato = max(fw0, fh0)
            val red = when { lato / 8 >= 900 -> 8; lato / 4 >= 900 -> 4; lato / 2 >= 900 -> 2; else -> 1 }
            val f = decode(focusJpeg, red); val b = decode(bgJpeg, red)
            pf = f; pb = b
            if (f.empty() || b.empty() || f.size() != b.size()) { failReason = "immagini non leggibili"; return false }
            val w = register(f, b)
            if (w == null) { failReason = "registrazione non riuscita (le foto non si sovrappongono)"; return false }
            wPrev = w
            val fw = Mat()
            warpBand(f, w, 1.0, 0, 0, b.cols(), b.rows(), fw, Imgproc.INTER_LANCZOS4)
            val k = minOf(1.0, 1000.0 / max(fw.cols(), fw.rows()))
            val lavoro = Size(Math.round(fw.cols() * k).toDouble(), Math.round(fw.rows() * k).toDouble())
            val img = Mat(); Imgproc.resize(fw, img, lavoro, 0.0, 0.0, Imgproc.INTER_AREA)
            imgWork = img
            try {
                val due = ModelloProfondita.mappa(img, orientamento, ancore)
                auto = Mat().also { Core.extractChannel(due, it, 0) }
                autoSenza = Mat().also { Core.extractChannel(due, it, 1) }
                autoBordo = Mat().also { Core.extractChannel(due, it, 2) }
                autoSagoma = Mat().also { Core.extractChannel(due, it, 3) }
                due.release()
            } catch (t: Throwable) {
                android.util.Log.e("Bokeh", "profondità", t)
                fillNote = "Profondità non disponibile: ${t.message ?: t.javaClass.simpleName}"
                auto = Mat(img.rows(), img.cols(), CvType.CV_32F, Scalar(1.0))        // tutto nitido: si può usare il pennello
            }
            val nitido = Mat(); Imgproc.threshold(auto!!, nitido, 1.0 - Math.pow(0.25, ModelloProfondita.curva), 1.0, Imgproc.THRESH_BINARY)
            sbFrac = estimateSb(fw, b, nitido)
            nitido.release(); fw.release()
            comp = Composer(f, b, w, sbFrac)
            comp?.sagoma = autoSagoma
            val scala = 1.0 / sqrt(abs(w[0] * w[4] - w[1] * w[3]))
            diag = String.format(java.util.Locale.US, "Sfondo già sfocato ≈ %.1f%% del lato · scala %.3f · anteprima %d×%d",
                sbFrac * 100, scala, b.cols(), b.rows())
            return true
        } catch (t: Throwable) {
            failReason = t.message ?: t.javaClass.simpleName
            return false
        }
    }

    /** Per disegnare dal vivo: [foto a fuoco, livello inferiore (null nella coppia 0–1), livello superiore].
     *  Le maschere sono a bordo netto, nel canale alfa. Nessuna sfocatura viene calcolata qui. */
    @Volatile var lastCircles: FloatArray? = null         // luci attive (cx, cy, r nella foto a fuoco), per mostrarle nella modalità LUCI

    fun layers(strokes: List<FloatArray>?, lights: Boolean = false, ringSens: Double = RING_SENS): Array<Bitmap?>? {
        val c = comp ?: return null
        val m = makeAssign(strokes)
        val res = arrayOfNulls<Bitmap>(2)          // [foto a fuoco, mappa in grigi]
        try {
            scoped {
                fun bmp(x: Mat): Bitmap {
                    val b = Bitmap.createBitmap(x.cols(), x.rows(), Bitmap.Config.ARGB_8888); Utils.matToBitmap(x, b); return b
                }
                val f = mat(); c.warpFocus(f)
                val rgba = mat(); Imgproc.cvtColor(f, rgba, Imgproc.COLOR_BGR2RGBA)
                res[0] = bmp(rgba)
                val g8 = mat(); m.convertTo(g8, CvType.CV_8U, 255.0, 0.0)
                val q = mat(); Imgproc.cvtColor(g8, q, Imgproc.COLOR_GRAY2RGBA)
                res[1] = bmp(q)
            }
        } finally { m.release() }
        if (lights) {
            c.ringSens = ringSens
            val l = c.lightList(strokes)
            lastCircles = FloatArray(l.size * 3) { val k = it / 3; when (it % 3) { 0 -> l[k][0].toFloat(); 1 -> l[k][1].toFloat(); else -> l[k][2].toFloat() } }
        } else lastCircles = null
        return res
    }


    /** Bordo naturale degli oggetti davanti (anche con D a zero). Il pennello scuro li lascia sfocare. */
    private fun bordoNaturale(c: Composer, out: Mat, strokes: List<FloatArray>?) {
        val base = autoBordo ?: return
        scoped {
            val a = mat(); base.copyTo(a)
            for (st in strokes.orEmpty()) if (st[0].toInt() == 502 && st.size >= 6 && st[2] <= 0.5f) {
                val p = track(Mat.zeros(a.rows(), a.cols(), CvType.CV_32F))
                val rad = st[1] * max(a.cols(), a.rows()).toDouble()
                stamp(p, st, 4, st[1], STROKE_SOFT + st[3] * 0.6 * rad, 1.0)
                mescola(a, p, 0.0)
            }
            for (st in strokes.orEmpty()) if (st[0].toInt() == 903) zonaCopia(a.cols(), a.rows(), st)?.let {
                mescola(a, it, 0.0); it.release()                   // lì non si rimette la foto originale
            }
            for (st in strokes.orEmpty()) if (st[0].toInt() == 905) zonaContorno(a.cols(), a.rows(), st)?.let {
                mescola(a, it, 0.0); it.release()
            }
            for (st in strokes.orEmpty()) if (st[0].toInt() == 904 && st.size >= 4) {
                val fascia = track(fasciaAlone(a.cols(), a.rows(), st).first)
                val f = mat(); fascia.convertTo(f, CvType.CV_32F, 1.0 / 255.0, 0.0)
                mescola(a, f, 0.0)                                  // neanche lungo i fili ripassati con Alone
            }
            c.rimettiBordo(out, a)
        }
    }

    private var rispostaFili: FloatArray? = null          // quanto ogni pixel somiglia a una linea sottile, chiara o scura
    private val percorsiFili = java.util.IdentityHashMap<FloatArray, FloatArray>()

    /** Per ogni passata del pennello Fili [900, raggio, punti...] il percorso del filo trovato dentro la passata. */
    private fun percorsi(strokes: List<FloatArray>?): List<FloatArray> {
        val img = imgWork ?: return emptyList()
        return strokes.orEmpty().filter { it.size >= 6 && it[0].toInt() == 900 }
            .map { st -> percorsiFili[st] ?: segui(img, st).also { percorsiFili[st] = it } }
    }

    private fun risposta(img: Mat): FloatArray = rispostaFili ?: FloatArray(img.rows() * img.cols()).also { r ->
        scoped {
            val gr = mat(); Imgproc.cvtColor(img, gr, Imgproc.COLOR_BGR2GRAY)
            val k = track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(7.0, 7.0)))
            val chiare = mat(); Imgproc.morphologyEx(gr, chiare, Imgproc.MORPH_TOPHAT, k)
            val scure = mat(); Imgproc.morphologyEx(gr, scure, Imgproc.MORPH_BLACKHAT, k)
            Core.max(chiare, scure, chiare)
            val f = mat(); chiare.convertTo(f, CvType.CV_32F)
            val s = mat(); blur(f, s, 0.8)
            clip(s, 0.0, 45.0)
            s.get(0, 0, r)
        }
        rispostaFili = r
    }

    /** Sceglie, punto per punto lungo la passata, lo scostamento che segue la linea senza salti (programmazione dinamica). */
    private fun segui(img: Mat, st: FloatArray): FloatArray {
        val resp = risposta(img); val w = img.cols(); val h = img.rows()
        val xs = ArrayList<Float>(); val ys = ArrayList<Float>()
        var i = 2
        while (i + 3 < st.size) {                                  // campiona la passata ogni pixel
            val ax = st[i] * w; val ay = st[i + 1] * h; val bx = st[i + 2] * w; val by = st[i + 3] * h
            val n = Math.hypot((bx - ax).toDouble(), (by - ay).toDouble()).toInt() + 1
            for (j in 0 until n) { xs.add(ax + (bx - ax) * j / n); ys.add(ay + (by - ay) * j / n) }
            i += 2
        }
        val n = xs.size
        if (n < 2) return FloatArray(0)
        val sx = FloatArray(n) { p -> var s = 0f; for (d in -4..4) s += xs[(p + d).coerceIn(0, n - 1)]; s / 9 }
        val sy = FloatArray(n) { p -> var s = 0f; for (d in -4..4) s += ys[(p + d).coerceIn(0, n - 1)]; s / 9 }
        val raggio = Math.round(st[1] * max(w, h)).coerceIn(5, 24)
        val m = 2 * raggio + 1
        fun valore(x: Float, y: Float): Float {
            val cx = x.coerceIn(0f, w - 1.001f); val cy = y.coerceIn(0f, h - 1.001f)
            val ix = cx.toInt(); val iy = cy.toInt(); val fx = cx - ix; val fy = cy - iy; val o = iy * w + ix
            return (resp[o] * (1 - fx) + resp[o + 1] * fx) * (1 - fy) + (resp[o + w] * (1 - fx) + resp[o + w + 1] * fx) * fy
        }
        val px = Array(n) { FloatArray(m) }; val py = Array(n) { FloatArray(m) }
        val indietro = Array(n) { IntArray(m) }
        var acc = FloatArray(m)
        for (p in 0 until n) {
            var tx = sx[minOf(n - 1, p + 1)] - sx[maxOf(0, p - 1)]; var ty = sy[minOf(n - 1, p + 1)] - sy[maxOf(0, p - 1)]
            val l = Math.hypot(tx.toDouble(), ty.toDouble()).toFloat() + 1e-6f; tx /= l; ty /= l
            val nuovo = FloatArray(m)
            for (o in 0 until m) {
                px[p][o] = sx[p] - ty * (o - raggio); py[p][o] = sy[p] + tx * (o - raggio)
                var meglio = 0f
                if (p > 0) {
                    meglio = acc[o]; indietro[p][o] = o
                    for (q in intArrayOf(o - 1, o + 1)) if (q in 0 until m && acc[q] - 4f > meglio) { meglio = acc[q] - 4f; indietro[p][o] = q }
                }
                nuovo[o] = meglio + valore(px[p][o], py[p][o])
            }
            acc = nuovo
        }
        var o = 0
        for (q in 1 until m) if (acc[q] > acc[o]) o = q
        val out = FloatArray(2 * n)
        for (p in n - 1 downTo 0) { out[2 * p] = px[p][o] / w; out[2 * p + 1] = py[p][o] / h; o = indietro[p][o] }
        return out
    }

    fun preview(tau: Double, lvB: DoubleArray, lvM: DoubleArray, strokes: List<FloatArray>? = null, rings: Boolean = false, ringSens: Double = RING_SENS): Bitmap? {
        val c = comp ?: return null
        c.ringSens = ringSens
        if (rings) { c.active = c.lightList(strokes); ringCount = c.numCircles() }
        val raw = makeAssign(strokes)
        var lvs: Lv? = null
        var fr: Frame? = null
        val out = Mat(c.H, c.W, CvType.CV_8UC3)
        val rgba = Mat()
        try {
            val sl = sigmasLow(lvB)
            val lv = ammorbidisci(raw, lvM); lvs = lv
            fr = c.build(lv, sl, rings)
            if (rings) c.preparaAnelli(fr, raw)                  // le luci si assegnano con le maschere a bordo netto: M0/Mn non le cambiano
            c.renderBand(fr, lv, 0, 0, c.W, c.H, out, rings)
            bordoNaturale(c, out, strokes)
            c.disegnaFili(out, percorsi(strokes))
            Imgproc.cvtColor(out, rgba, Imgproc.COLOR_BGR2RGBA)
            val bmp = Bitmap.createBitmap(c.W, c.H, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(rgba, bmp)
            return bmp
        } finally {
            fr?.release(); raw.release(); lvs?.release(); out.release(); rgba.release()
        }
    }

    /** Elaborazione finale a piena risoluzione, a bande. Ritorna i byte del JPEG (EXIF della foto a fuoco copiato) o null. */
    fun renderFinal(tau: Double, lvB: DoubleArray, lvM: DoubleArray, strokes: List<FloatArray>? = null,
                    rings: Boolean = false, ringSens: Double = RING_SENS): ByteArray? {
        if (auto == null) return null
        val p = pb ?: return null
        var f: Mat? = null; var g: Mat? = null; var c: Composer? = null
        var raw: Mat? = null; var lvs: Lv? = null; var fr: Frame? = null; var out: Mat? = null
        try {
            f = decode(focusJpeg, 1); g = decode(bgJpeg, 1)
            if (f.empty() || g.empty()) { failReason = "memoria insufficiente"; return null }
            val rx = f.cols().toDouble() / p.cols(); val ry = f.rows().toDouble() / p.rows()
            val wF = doubleArrayOf(wPrev[0], wPrev[1], wPrev[2] * rx, wPrev[3], wPrev[4], wPrev[5] * ry)
            c = Composer(f, g, wF, sbFrac)
            c.ringSens = ringSens
            if (rings) c.active = c.lightList(strokes)
            val rw = makeAssign(strokes); raw = rw
            val sl = sigmasLow(lvB)
            val lv = ammorbidisci(rw, lvM); lvs = lv
            fr = c.build(lv, sl, rings)
            if (rings) c.preparaAnelli(fr, rw)
            out = Mat(c.H, c.W, CvType.CV_8UC3)
            val bandH = max(16, 1_500_000 / c.W)
            var y = 0
            while (y < c.H) {
                val bh = minOf(bandH, c.H - y)
                c.renderBand(fr, lv, 0, y, c.W, bh, out, rings)
                y += bh
            }
            bordoNaturale(c, out, strokes)
            c.disegnaFili(out, percorsi(strokes))
            val enc = MatOfByte()
            Imgcodecs.imencode(".jpg", out, enc, MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 95))
            val bytes = enc.toArray(); enc.release()
            return copyExif(focusJpeg, bytes)
        } catch (t: Throwable) {
            failReason = t.message ?: t.javaClass.simpleName
            return null
        } finally {
            fr?.release(); raw?.release(); lvs?.release(); out?.release(); c?.release(); f?.release(); g?.release()
        }
    }

    fun release() {
        comp?.release(); comp = null
        pf?.release(); pf = null
        pb?.release(); pb = null
        auto?.release(); auto = null
        autoSenza?.release(); autoSenza = null
        autoBordo?.release(); autoBordo = null
        autoSagoma?.release(); autoSagoma = null
        imgWork?.release(); imgWork = null
        barriere?.release(); barriere = null
        nuclei?.release(); nuclei = null
        for (cch in listOf(lvView)) { cch.mappa?.release(); cch.mappa = null; cch.applied.clear() }
    }

    /** Inserisce nel JPEG nuovo il segmento APP1/Exif di quello originale (orientamento, modello, data...). */
    private fun copyExif(orig: ByteArray, neu: ByteArray): ByteArray {
        var i = 2
        while (i + 4 < orig.size && (orig[i].toInt() and 0xFF) == 0xFF) {
            val marker = orig[i + 1].toInt() and 0xFF
            val len = ((orig[i + 2].toInt() and 0xFF) shl 8) or (orig[i + 3].toInt() and 0xFF)
            if (marker == 0xDA) break
            if (marker == 0xE1 && i + 9 < orig.size &&
                orig[i + 4] == 'E'.code.toByte() && orig[i + 5] == 'x'.code.toByte() &&
                orig[i + 6] == 'i'.code.toByte() && orig[i + 7] == 'f'.code.toByte()) {
                val seg = orig.copyOfRange(i, i + 2 + len)
                val res = ByteArray(2 + seg.size + neu.size - 2)
                res[0] = neu[0]; res[1] = neu[1]                    // SOI
                System.arraycopy(seg, 0, res, 2, seg.size)
                System.arraycopy(neu, 2, res, 2 + seg.size, neu.size - 2)
                return res
            }
            i += 2 + len
        }
        return neu
    }
}
