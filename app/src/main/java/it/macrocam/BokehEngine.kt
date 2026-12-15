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
import kotlin.math.ln
import kotlin.math.max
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
 * b:   cursore B da 0 a 1 (0 = nessuna sfocatura extra; 1 = B_MAX_FRAC del lato lungo, con risposta più dolce all'inizio)
 *
 * Tutte le dimensioni "in pixel" sono ricondotte a frazioni del lato lungo (LAVORO = 1000, LOW = 504,
 * pari ai valori che nel codice Python valevano per una foto da 2016 px), quindi anteprima e finale si somigliano.
 */

private const val LAVORO = 1000.0       // lato lungo di lavoro per mappa di sfocatura e alpha
// Anelli (bokeh dei punti luce), portati da bokeh_blur.py. Il disco viene dalla seconda foto, ridotto o ingrandito fino a R = RING_GROWTH * sigma.
private const val RING_SENS = 30.0       // soglia di Hough: più bassa = più cerchi
private const val RING_GROWTH = 2.0      // raggio del disco / sigma della sfocatura del livello
private const val RING_EXP = 1.5         // luminosità ∝ k^-1.5 (k = R / r), come nello script
private const val RING_SHARPEN = 0.6
private const val RING_GAIN = 2.0         // moltiplicatore globale della luce dei dischi
private const val RING_HIGHLIGHT = 3.0   // quanto riespandere i nuclei saturi prima dell'attenuazione (1 = nessuna)
private const val RING_MAX = 120         // numero massimo di cerchi usati
private const val RING_OVER = 0.0        // quota del disco che passa anche sopra il soggetto: 0 = tagliato dalla sagoma, 1 = sempre sovrapposto

private const val LOW = 504.0           // lato lungo delle mappe a bassa risoluzione (in Python: k=0.25 su 2016 px)
private const val EDGE_MAX = 14.0       // M=1 -> sfocatura del bordo della maschera: sigma 1 + 14 px a risoluzione LAVORO (~1.4% del lato lungo)
private const val B_MAX_FRAC = 0.06     // B=1 -> sfocatura gaussiana aggiuntiva del 6% del lato lungo (121 px su 2016 px)

private val FRAZIONI = doubleArrayOf(0.08, 0.18, 0.35, 0.60, 1.0)   // sfocatura dei livelli 1..5, frazione di B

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

/** Calcolata UNA volta: sfocatura locale propagata lungo i bordi (99 = nessuna evidenza -> sfondo). Risoluzione di lavoro. */
private fun computeSMap(fw: Mat): Mat {
    val sc = LAVORO / max(fw.rows(), fw.cols()).toDouble()
    val (g, sig0, den) = stimaBlur(fw, sc, 8.0)
    val s = Mat()
    scoped {
        val thr = percentilePos(den, 0.35)
        val af = mat(); Core.compare(den, Scalar(thr), af, Core.CMP_GE)
        val wgt = mat(); af.convertTo(wgt, CvType.CV_32F, 1.0 / 255.0, 0.0)
        val g01 = mat(); g.convertTo(g01, CvType.CV_32F, 1.0 / 255.0, 0.0)
        val r = max(4, (0.03 * max(g.rows(), g.cols())).toInt())
        val sw = mat(); Core.multiply(sig0, wgt, sw)
        val num = mat(); guided(g01, sw, r, 2e-3, num)
        val d2 = mat(); guided(g01, wgt, r, 2e-3, d2)
        val ev = mat(); Core.compare(d2, Scalar(0.2), ev, Core.CMP_GT)
        val dm = mat(); Core.max(d2, Scalar(0.2), dm)
        val q = mat(); Core.divide(num, dm, q)
        s.create(q.rows(), q.cols(), CvType.CV_32F); s.setTo(Scalar(99.0))
        q.copyTo(s, ev)
    }
    g.release(); sig0.release(); den.release()
    return s
}

private fun keepLarge(m: Mat, amin: Int, sc: Scope): Mat {
    val labels = sc.mat(); val stats = sc.mat(); val cent = sc.mat()
    val n = Imgproc.connectedComponentsWithStats(m, labels, stats, cent, 8, CvType.CV_32S)
    val st = IntArray(n * 5); stats.get(0, 0, st)
    val lab = IntArray(labels.total().toInt()); labels.get(0, 0, lab)
    val out = ByteArray(lab.size)
    for (i in lab.indices) if (st[lab[i] * 5 + Imgproc.CC_STAT_AREA] >= amin && lab[i] != 0) out[i] = -1
    val res = sc.mat(); res.create(m.rows(), m.cols(), CvType.CV_8UC1); res.put(0, 0, out)
    return res
}

/** Opacità graduale della foto a fuoco alla risoluzione di lavoro (dipende da T, costa pochi ms). Chi chiama rilascia. */
private fun alphaWork(s: Mat, tau: Double, edge: Double = 1.0): Mat {
    val out = Mat()
    scoped {
        val lo = tau * 0.6; val hi = tau * 1.4; val dd = hi - lo
        val x = mat(); s.convertTo(x, CvType.CV_32F, -1.0 / dd, hi / dd); clip(x, 0.0, 1.0)
        val x2 = mat(); Core.multiply(x, x, x2)
        val t = mat(); x.convertTo(t, CvType.CV_32F, -2.0, 3.0)
        val a = mat(); Core.multiply(x2, t, a)                        // smoothstep
        val bin = mat(); Core.compare(a, Scalar(0.5), bin, Core.CMP_GT)
        val kept = keepLarge(bin, 400, this)                          // via le isole piccole
        val gate = mat()
        Imgproc.dilate(kept, gate, track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(15.0, 15.0))))
        val gf = mat(); gate.convertTo(gf, CvType.CV_32F, 1.0 / 255.0, 0.0)
        val gb = mat(); blur(gf, gb, 3.0)
        val ag = mat(); Core.multiply(a, gb, ag)
        blur(ag, out, edge); clip(out, 0.0, 1.0)                        // edge = sigma di sfumatura del bordo (1.0 = comportamento originale)
    }
    return out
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

private class Frame(val aS: Mat) {
    val ringS = Mat()
    val bS = ArrayList<Mat>()          // sfondo sintetico a bassa risoluzione (canali B,G,R)
    val fondoBlur = ArrayList<Mat>()   // sfondo completo con sfocatura extra (solo se B > 0)
    val sig = DoubleArray(6)           // sigma (px a piena risoluzione) dei livelli 0..5
    val mid = ArrayList<Mat>()         // livelli intermedi 1/4, 1/2, 3/4 (B,G,R per ciascuno), solo se c'è il pennello LIVELLO
    fun release() {
        aS.release(); ringS.release()
        for (m in bS) m.release(); for (m in fondoBlur) m.release(); for (m in mid) m.release()
        bS.clear(); fondoBlur.clear(); mid.clear()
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
    private val circles: List<DoubleArray> by lazy {
        val res = ArrayList<DoubleArray>()
        scoped {
            val sc = minOf(1.0, 1500.0 / max(W, H))
            val small = mat(); if (sc < 1.0) Imgproc.resize(bg, small, Size(0.0, 0.0), sc, sc, Imgproc.INTER_AREA) else bg.copyTo(small)
            val gray = mat(); Imgproc.cvtColor(small, gray, Imgproc.COLOR_BGR2GRAY)
            val g2 = mat(); Imgproc.GaussianBlur(gray, g2, Size(5.0, 5.0), 1.5)
            val sh = small.rows()
            val cc = mat()
            Imgproc.HoughCircles(g2, cc, Imgproc.HOUGH_GRADIENT, 1.0, max(5.0, sh * 0.02), 100.0, RING_SENS,
                max(3, (sh * 0.01).toInt()), (sh * 0.12).toInt())
            for (i in 0 until minOf(cc.cols(), RING_MAX)) { val v = cc.get(0, i); res.add(doubleArrayOf(v[0] / sc, v[1] / sc, v[2] / sc)) }
        }
        res
    }

    /** Sigma della sfocatura (px a piena risoluzione) nel punto, dalle maschere annidate. 0 = nitido. */
    private fun sigmaAt(fr: Frame, m: List<Mat>, cx: Double, cy: Double): Double {
        val u = (cx / W * m[0].cols()).toInt().coerceIn(0, m[0].cols() - 1)
        val v = (cy / H * m[0].rows()).toInt().coerceIn(0, m[0].rows() - 1)
        val mv = DoubleArray(5) { m[it].get(v, u)[0] }
        var sgm = 0.0
        for (n in 1..5) sgm += (if (n < 5) mv[n - 1] - mv[n] else mv[4]).coerceIn(0.0, 1.0) * fr.sig[n]
        return sgm
    }

    /** Somma in luce lineare i dischi della seconda foto, alla dimensione data dal livello, sulle sole bande che li toccano. */
    private fun aggiungiAnelli(accs: List<Mat>, fr: Frame, m: List<Mat>, occl: Mat, x0: Int, y0: Int, bw: Int, bh: Int) {
        val lista = ArrayList<DoubleArray>()
        for (cc in circles) {
            val sg = sigmaAt(fr, m, cc[0], cc[1])
            if (sg < 0.5 || cc[2] > 520) continue
            val R = RING_GROWTH * sg; val e = 1.5 * R + 2
            if (cc[0] + e < x0 || cc[0] - e > x0 + bw || cc[1] + e < y0 || cc[1] - e > y0 + bh) continue
            lista.add(doubleArrayOf(cc[0], cc[1], cc[2], R))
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
                val crop = mat(); track(bg.submat(sy0, sy1, sx0, sx1)).convertTo(crop, CvType.CV_32FC3, 1.0 / 255.0)
                srgbToLinear(crop)
                // sfondo da sottrarre: media + mezza deviazione standard sull'anello attorno alla luce
                val ring = track(Mat.zeros(crop.rows(), crop.cols(), CvType.CV_8U))
                Imgproc.circle(ring, Point(cx - sx0, cy - sy0), (1.95 * r).roundToInt(), Scalar(255.0), max(1, (0.3 * r).roundToInt()))
                val mean = MatOfDouble(); val std = MatOfDouble(); Core.meanStdDev(crop, mean, std, ring)
                val mu = mean.toArray(); val sd = std.toArray(); mean.release(); std.release()
                val sub = Scalar(mu[0] + 0.25 * sd[0], mu[1] + 0.25 * sd[1], mu[2] + 0.25 * sd[2])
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
                wmk.convertTo(wmk, CvType.CV_32F, minOf(6.0, Math.pow(k, -RING_EXP)) * RING_GAIN, 0.0)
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

    fun build(m1: Mat, bFrac: Double, fraz: DoubleArray, anelli: Boolean = false): Frame {
        val fr = Frame(Mat())
        scoped {
            val wbg0 = mat(); sampleBand(m1, ws, hs, 0, 0, ws, hs, wbg0)
            // sorgente della sfocatura: solo lo sfondo, senza la fascia di bordo (dove il colore del soggetto sbava)
            val wbg = mat(); Imgproc.erode(wbg0, wbg, track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(5.0, 5.0))))
            // con gli anelli la sfocatura parte da una foto senza le luci originali (sostituite dallo sfondo attorno)
            val src: List<Mat> = if (anelli && circles.isNotEmpty()) {
                val cl = fsLow.map { val x = mat(); it.copyTo(x); x }
                val ls = ws.toDouble() / W
                for (cc in circles) {
                    val cx = cc[0] * ls; val cy = cc[1] * ls; val r = cc[2] * ls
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
            for (lv in 0..4) {
                val sg = max(1.8, fraz[lv] * bFrac * LOW)
                fr.sig[lv + 1] = sg * W / ws.toDouble()      // almeno 1,8 px: deve riempire la fascia esclusa
                val d = mat(); blur(wbg, d, sg); val den = mat(); Core.add(d, Scalar(0.02), den)
                for (c in 0..2) {
                    val fw = mat(); Core.multiply(src[c], wbg, fw, 1.0, CvType.CV_32F)
                    val fb = mat(); blur(fw, fb, sg)
                    val fs = mat(); Core.addWeighted(fb, 1.0, src[c], 0.02, 0.0, fs)   // 2% della foto: niente buchi scuri dove mancano sorgenti
                    val out = Mat(); Core.divide(fs, den, out); fr.mid.add(out)
                }
            }
        }
        return fr
    }

    /** La foto a fuoco allineata al fondo, alla stessa dimensione dell'anteprima (serve solo alla tinta rossa). */
    fun warpFocus(dst: Mat) { warpBand(fuoco, wm, 1.0, 0, 0, W, H, dst, Imgproc.INTER_LINEAR) }

    fun renderBand(fr: Frame, m: List<Mat>, x0: Int, y0: Int, bandW: Int, bandH: Int, out: Mat, anelli: Boolean = false) {
        scoped {
            val fb = mat(); warpBand(fuoco, wm, 1.0, x0, y0, bandW, bandH, fb, Imgproc.INTER_LANCZOS4)
            val fch = ArrayList<Mat>(); Core.split(fb, fch); fch.forEach { track(it) }
            val mk = m.map { val x = mat(); sampleBand(it, W, H, x0, y0, bandW, bandH, x); x }
            // peso di ogni livello: i livelli sono annidati, quindi le differenze sono >= 0 e la somma fa 1
            val w = Array(6) { n ->
                val d = mat()
                when (n) {
                    0 -> mk[0].convertTo(d, CvType.CV_32F, -1.0, 1.0)
                    5 -> mk[4].copyTo(d)
                    else -> Core.subtract(mk[n - 1], mk[n], d)
                }
                clip(d, 0.0, 1.0); d
            }
            val accs = ArrayList<Mat>()
            for (c in 0..2) {
                val f32 = mat(); fch[c].convertTo(f32, CvType.CV_32F)
                val acc = mat(); Core.multiply(f32, w[0], acc)
                for (n in 1..5) {
                    val b = mat(); sampleBand(fr.mid[(n - 1) * 3 + c], W, H, x0, y0, bandW, bandH, b)
                    val t = mat(); Core.multiply(b, w[n], t); Core.add(acc, t, acc)
                }
                accs.add(acc)
            }
            if (anelli && circles.isNotEmpty()) aggiungiAnelli(accs, fr, m, mk[0], x0, y0, bandW, bandH)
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

// ---------------------------------------------------------------------------------------------
// Interfaccia per l'Activity
// ---------------------------------------------------------------------------------------------
class BokehJob(private val focusJpeg: ByteArray, private val bgJpeg: ByteArray) {
    var failReason = ""
        private set
    private var pf: Mat? = null
    private var pb: Mat? = null
    private var wPrev = DoubleArray(6)
    private var sMap: Mat? = null
    private var sbFrac = 0.006
    private var comp: Composer? = null
    private var autoLv = false     // true: i livelli 1..5 nascono dalla mappa di profondità della sequenza di fuoco

    /** Sfocatura gaussiana aggiuntiva (frazione del lato lungo) per la posizione b del cursore.
     *  Ampiezza FISSA, indipendente da quanto la seconda foto risulti sfocata: così il cursore ha sempre un effetto visibile. */
    /** Cursore M (0..1) -> sigma di sfumatura del bordo. Quadratico: più fine vicino a 0, dove 0 = comportamento originale. */
    private fun edgeSigma(v: Double): Double = 1.0 + EDGE_MAX * v * v

    /** Le 5 maschere annidate: la 1 è lo sfondo stimato (T, M), le altre nascono vuote; poi si rigiocano i ritocchi. */
    private fun makeLevels(s: Mat, tau: Double, edgeCursor: Double, strokes: List<FloatArray>?): List<Mat> {
        val edge = edgeSigma(edgeCursor)
        val aw = alphaWork(s, tau, edge)
        val m1 = Mat(); aw.convertTo(m1, CvType.CV_32F, -1.0, 1.0); aw.release(); clip(m1, 0.0, 1.0)
        val m = listOf(m1) + List(4) { Mat.zeros(m1.rows(), m1.cols(), CvType.CV_32F) }
        if (autoLv) autoLevels(s, tau, m)
        val sg = max(2.0, edge)
        for (st in strokes.orEmpty()) {
            val code = st[0].toInt()
            if (code > 100) {                                   // RIEMPI: indice = livello - 1
                val i = code - 101
                if (i in 1..4) m[i - 1].copyTo(m[i])
                continue
            }
            val k = abs(code) - 1
            if (k !in 0..4 || st.size < 4) continue
            if (code > 0) {
                stamp(m[k], st, 2, st[1], sg, 1.0)
                if (k > 0) Core.min(m[k], m[k - 1], m[k])       // mai oltre il livello inferiore
            } else for (j in k..4) stamp(m[j], st, 2, st[1], sg, 0.0)
        }
        return m
    }

    /** Livelli 2..5 dalla profondità: soglie crescenti oltre il bordo dello sfondo, annidate (ognuna dentro la precedente). */
    private fun autoLevels(s: Mat, tau: Double, m: List<Mat>) {
        val c0 = tau * 1.4
        val ref = max(percentilePos(s, 0.92), c0 + 1.2)
        val span = ref - c0
        val cen = doubleArrayOf(0.14, 0.34, 0.58, 0.82)
        val w = max(0.15, span * 0.09)
        scoped {
            for (n in 1..4) {
                val c = c0 + span * cen[n - 1]
                val x = mat(); s.convertTo(x, CvType.CV_32F, 1.0 / (2 * w), 0.5 - c / (2 * w)); clip(x, 0.0, 1.0)
                val x2 = mat(); Core.multiply(x, x, x2)
                val t = mat(); x.convertTo(t, CvType.CV_32F, -2.0, 3.0)
                Core.multiply(x2, t, m[n])                                   // smoothstep
                Core.min(m[n], m[n - 1], m[n])
            }
        }
    }

    /**
     * Variante AUTONOMA di prepare(): oltre alle due foto usa tutta la sequenza di fuoco (FocusStack).
     * Se la sequenza non è utilizzabile resta la stima dai bordi di prepare() (comportamento di prima).
     */
    fun prepareAuto(stack: FocusStack): Boolean {
        if (!prepare()) return false
        val f = pf ?: return true
        val b = pb ?: return true
        val s0 = sMap ?: return true
        val fwM = Mat(); val g01 = Mat()
        var dep: Mat? = null
        try {
            warpBand(f, wPrev, 1.0, 0, 0, b.cols(), b.rows(), fwM, Imgproc.INTER_LINEAR)
            val sz = s0.size()
            scoped {
                val gr = mat(); Imgproc.cvtColor(fwM, gr, Imgproc.COLOR_BGR2GRAY)
                val rs = mat(); Imgproc.resize(gr, rs, sz, 0.0, 0.0, Imgproc.INTER_AREA)
                rs.convertTo(g01, CvType.CV_32F, 1.0 / 255.0, 0.0)
            }
            dep = stack.compute(sz, g01)
            val d = dep
            if (d != null && stack.meanConf >= 0.05) {
                val s = Mat()
                Core.max(d, Scalar(0.0), s)
                s.convertTo(s, CvType.CV_32F, 1.0 / DEP_PER_S, 0.0)       // stessa unità della mappa dei bordi: T, M e B funzionano come prima
                s0.release(); sMap = s; autoLv = true
                val aw1 = alphaWork(s, 1.0)
                sbFrac = estimateSb(fwM, b, aw1); aw1.release()
                comp?.release(); comp = Composer(f, b, wPrev, sbFrac)
                diag += String.format(java.util.Locale.US, " · profondità da %d scatti (affidabilità %.0f%%, non allineati %d)",
                    stack.count(), stack.meanConf * 100, stack.failedAlign)
            } else {
                diag += " · sequenza non affidabile: uso la stima dai bordi"
            }
        } catch (t: Throwable) {
            diag += " · profondità non riuscita (" + (t.message ?: t.javaClass.simpleName) + "): uso la stima dai bordi"
            autoLv = false
        } finally {
            fwM.release(); g01.release(); dep?.release()
        }
        return true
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

    /** Modo 1: scala fissa. Modo 2 (spread): la stessa curva distesa sui soli n livelli usati, così l'ultimo vale B. */
    private fun frazioni(m: List<Mat>, spread: Boolean): DoubleArray {
        if (!spread) return FRAZIONI
        var n = 1
        for (k in 1..4) {
            val t = Mat(); Imgproc.threshold(m[k], t, 0.5, 1.0, Imgproc.THRESH_BINARY)
            if (Core.countNonZero(t) > 0) n = k + 1
            t.release()
        }
        val curva = doubleArrayOf(0.0) + FRAZIONI
        return DoubleArray(5) { i ->
            val x = minOf(5.0, (i + 1) * 5.0 / n)
            val j = minOf(4, x.toInt())
            curva[j] + (curva[j + 1] - curva[j]) * (x - j)
        }
    }

    private fun extraFrac(b: Double): Double {
        val c = b.coerceIn(0.0, 1.0)
        return if (c <= 0.0) 0.0 else B_MAX_FRAC * Math.pow(c, 1.5)
    }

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
            val s = computeSMap(fw)
            sMap = s
            val aw1 = alphaWork(s, 1.0)                         // stima dello sfondo con T=1.0 come nel codice originale
            sbFrac = estimateSb(fw, b, aw1)
            aw1.release(); fw.release()
            comp = Composer(f, b, w, sbFrac)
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
    fun layers(tau: Double, edgeCursor: Double, strokes: List<FloatArray>?, pair: Int): Array<Bitmap?>? {
        val c = comp ?: return null
        val s = sMap ?: return null
        val m = makeLevels(s, tau, edgeCursor, strokes)
        val res = arrayOfNulls<Bitmap>(3)
        try {
            scoped {
                fun bmp(x: Mat): Bitmap {
                    val b = Bitmap.createBitmap(x.cols(), x.rows(), Bitmap.Config.ARGB_8888); Utils.matToBitmap(x, b); return b
                }
                fun maschera(src: Mat): Bitmap {
                    val t = mat(); Imgproc.threshold(src, t, 0.5, 255.0, Imgproc.THRESH_BINARY)
                    val u = mat(); t.convertTo(u, CvType.CV_8U)
                    val q = mat(); Core.merge(listOf(u, u, u, u), q)
                    return bmp(q)
                }
                val f = mat(); c.warpFocus(f)
                val rgba = mat(); Imgproc.cvtColor(f, rgba, Imgproc.COLOR_BGR2RGBA)
                res[0] = bmp(rgba)
                if (pair > 0) res[1] = maschera(m[pair - 1])
                res[2] = maschera(m[pair])
            }
        } finally { m.forEach { it.release() } }
        return res
    }

    /** Anteprima a ~1000 px. Il Bitmap è nell'orientamento del sensore: l'Activity lo ruota come già fa per la miniatura. */
    fun preview(tau: Double, bCursor: Double, edgeCursor: Double = 0.0, strokes: List<FloatArray>? = null, spread: Boolean = false, rings: Boolean = false): Bitmap? {
        val c = comp ?: return null
        val s = sMap ?: return null
        val m = makeLevels(s, tau, edgeCursor, strokes)
        var fr: Frame? = null
        val out = Mat(c.H, c.W, CvType.CV_8UC3)
        val rgba = Mat()
        try {
            fr = c.build(m[0], extraFrac(bCursor), frazioni(m, spread), rings)
            c.renderBand(fr, m, 0, 0, c.W, c.H, out, rings)
            Imgproc.cvtColor(out, rgba, Imgproc.COLOR_BGR2RGBA)
            val bmp = Bitmap.createBitmap(c.W, c.H, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(rgba, bmp)
            return bmp
        } finally {
            fr?.release(); m.forEach { it.release() }; out.release(); rgba.release()
        }
    }

    /** Elaborazione finale a piena risoluzione, a bande. Ritorna i byte del JPEG (EXIF della foto a fuoco copiato) o null. */
    fun renderFinal(tau: Double, bCursor: Double, edgeCursor: Double = 0.0, strokes: List<FloatArray>? = null,
                    spread: Boolean = false, rings: Boolean = false): ByteArray? {
        val s = sMap ?: return null
        val p = pb ?: return null
        var f: Mat? = null; var g: Mat? = null; var c: Composer? = null
        var m: List<Mat>? = null; var fr: Frame? = null; var out: Mat? = null
        try {
            f = decode(focusJpeg, 1); g = decode(bgJpeg, 1)
            if (f.empty() || g.empty()) { failReason = "memoria insufficiente"; return null }
            val rx = f.cols().toDouble() / p.cols(); val ry = f.rows().toDouble() / p.rows()
            val wF = doubleArrayOf(wPrev[0], wPrev[1], wPrev[2] * rx, wPrev[3], wPrev[4], wPrev[5] * ry)
            c = Composer(f, g, wF, sbFrac)
            val lv = makeLevels(s, tau, edgeCursor, strokes); m = lv
            fr = c.build(lv[0], extraFrac(bCursor), frazioni(lv, spread), rings)
            out = Mat(c.H, c.W, CvType.CV_8UC3)
            val bandH = max(16, 1_500_000 / c.W)
            var y = 0
            while (y < c.H) {
                val bh = minOf(bandH, c.H - y)
                c.renderBand(fr, lv, 0, y, c.W, bh, out, rings)
                y += bh
            }
            val enc = MatOfByte()
            Imgcodecs.imencode(".jpg", out, enc, MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 95))
            val bytes = enc.toArray(); enc.release()
            return copyExif(focusJpeg, bytes)
        } catch (t: Throwable) {
            failReason = t.message ?: t.javaClass.simpleName
            return null
        } finally {
            fr?.release(); m?.forEach { it.release() }; out?.release(); c?.release(); f?.release(); g?.release()
        }
    }

    fun release() {
        comp?.release(); comp = null
        pf?.release(); pf = null
        pb?.release(); pb = null
        sMap?.release(); sMap = null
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

// =============================================================================================
// BOKEH AUTONOMO: profondità dalla sequenza di fuoco (depth from focus)
// Sostituisce la maschera disegnata a mano: l'app scatta da sola una serie di foto a passo costante
// in diottrie, la profondità di ogni pixel è il fuoco dove quel pixel è più nitido, e i livelli annidati
// del Composer (1 = sfondo, 2..5 = sempre più lontano) vengono riempiti dalla mappa di profondità.
// =============================================================================================
private const val DF_LONG = 640.0        // lato lungo (px) a cui si calcola la profondità
private const val DF_SIGMA = 3.0         // aggregazione spaziale della nitidezza
private const val DEP_PER_S = 0.45       // 1 unità di "s" (come la mappa dei bordi) = 0,45 diottrie dietro il fuoco

/** Piano degli scatti: diottrie a passo costante da 1 D (100 cm) alla distanza minima, dal più vicino al più lontano. */
object FocusPlan {
    fun build(effMin: Float, dFocus: Float, stepD: Float = 1.0f, maxFrames: Int = 22): FloatArray {
        val lo = 1f
        val span = effMin - lo
        if (span < 1f) return floatArrayOf(effMin)               // corsa troppo corta: resta il metodo a due scatti
        val n = (ceil(span / stepD).toInt() + 1).coerceIn(6, maxFrames)
        val st = span / (n - 1)
        val out = ArrayList<Float>()
        for (i in n - 1 downTo 0) {
            val d = lo + i * st
            if (i < n - 1 && abs(d - dFocus) < 0.4f * st) continue   // quel fuoco c'è già (primo scatto); il più vicino si scatta sempre
            out.add(d)
        }
        return out.toFloatArray()
    }
}

private fun edgeMag(g: Mat): Mat {
    val out = Mat()
    scoped {
        val s = mat(); blur(g, s, 1.2)
        val gx = mat(); val gy = mat()
        Imgproc.Sobel(s, gx, CvType.CV_32F, 1, 0)
        Imgproc.Sobel(s, gy, CvType.CV_32F, 0, 1)
        Core.magnitude(gx, gy, out)
    }
    return out
}

/** Passo di registrazione tra due frame consecutivi. W porta le coordinate di 't' in quelle di 'inp'. Null se non credibile. */
private fun eccStep(t: Mat, inp: Mat): DoubleArray? {
    val w = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    try {
        for (lvl in doubleArrayOf(0.25, 0.5, 1.0)) {
            val ti = Mat(); val ii = Mat(); val wl = Mat(2, 3, CvType.CV_32F); val none = Mat()
            try {
                Imgproc.resize(t, ti, Size(), lvl, lvl, Imgproc.INTER_AREA)
                Imgproc.resize(inp, ii, Size(), lvl, lvl, Imgproc.INTER_AREA)
                wl.put(0, 0, floatArrayOf(
                    w[0].toFloat(), w[1].toFloat(), (w[2] * lvl).toFloat(),
                    w[3].toFloat(), w[4].toFloat(), (w[5] * lvl).toFloat()))
                Video.findTransformECC(ti, ii, wl, Video.MOTION_AFFINE,
                    TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 100, 1e-6), none, 5)
                val fa = FloatArray(6); wl.get(0, 0, fa)
                w[0] = fa[0].toDouble(); w[1] = fa[1].toDouble(); w[2] = fa[2] / lvl
                w[3] = fa[3].toDouble(); w[4] = fa[4].toDouble(); w[5] = fa[5] / lvl
            } finally { ti.release(); ii.release(); wl.release(); none.release() }
        }
    } catch (e: Exception) {
        return null
    }
    val scala = sqrt(abs(w[0] * w[4] - w[1] * w[3]))
    if (scala.isNaN() || scala < 0.96 || scala > 1.04) return null           // tra due passi vicini l'ingrandimento cambia poco
    if (abs(w[2]) > 0.08 * t.cols() || abs(w[5]) > 0.08 * t.rows()) return null
    return w
}

/** Composizione di trasformazioni [a b tx c d ty]: prima p, poi w. */
private fun compose(w: DoubleArray, p: DoubleArray) = doubleArrayOf(
    w[0] * p[0] + w[1] * p[3], w[0] * p[1] + w[1] * p[4], w[0] * p[2] + w[1] * p[5] + w[2],
    w[3] * p[0] + w[4] * p[3], w[3] * p[1] + w[4] * p[4], w[3] * p[2] + w[4] * p[5] + w[5])

/** Riporta il frame nella geometria del frame di riferimento: dst(x) = src(p·x). */
private fun warpInv(src: Mat, p: DoubleArray, sz: Size): Mat {
    val dst = Mat()
    val m = Mat(2, 3, CvType.CV_64F)
    m.put(0, 0, *p)
    Imgproc.warpAffine(src, dst, m, sz, Imgproc.INTER_LINEAR or Imgproc.WARP_INVERSE_MAP, Core.BORDER_REPLICATE, Scalar(0.0))
    m.release()
    return dst
}

/** Nitidezza locale: modified Laplacian aggregato con una gaussiana. */
private fun sharpness(g: Mat, out: Mat) {
    scoped {
        val s = mat(); blur(g, s, 0.8)
        val kx = track(Mat(1, 3, CvType.CV_32F)); kx.put(0, 0, floatArrayOf(-1f, 2f, -1f))
        val ky = track(Mat(3, 1, CvType.CV_32F)); ky.put(0, 0, floatArrayOf(-1f, 2f, -1f))
        val a = mat(); Imgproc.filter2D(s, a, -1, kx)
        val b = mat(); Imgproc.filter2D(s, b, -1, ky)
        val aa = mat(); Core.absdiff(a, Scalar.all(0.0), aa)
        val bb = mat(); Core.absdiff(b, Scalar.all(0.0), bb)
        val ml = mat(); Core.add(aa, bb, ml)
        blur(ml, out, DF_SIGMA)
    }
}

/** Riempie i buchi (den ≈ 0) con interpolazione liscia dai pixel affidabili: piramide pull-push. */
private fun pushPull(num: Mat, den: Mat, out: Mat) {
    scoped {
        val ns = ArrayList<Mat>(); val ds = ArrayList<Mat>()
        ns.add(num); ds.add(den)
        while (minOf(ns.last().rows(), ns.last().cols()) > 8) {
            val a = mat(); val b = mat()
            Imgproc.resize(ns.last(), a, Size(), 0.5, 0.5, Imgproc.INTER_AREA)
            Imgproc.resize(ds.last(), b, Size(), 0.5, 0.5, Imgproc.INTER_AREA)
            ns.add(a); ds.add(b)
        }
        var cur = mat()
        val dm0 = mat(); Core.max(ds.last(), Scalar(1e-6), dm0); Core.divide(ns.last(), dm0, cur)
        for (l in ns.size - 2 downTo 0) {
            val up = mat(); Imgproc.resize(cur, up, ns[l].size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
            val dm = mat(); Core.max(ds[l], Scalar(1e-6), dm)
            val v = mat(); Core.divide(ns[l], dm, v)
            val al = mat(); ds[l].convertTo(al, CvType.CV_32F, 1.0 / 0.35, 0.0); clip(al, 0.0, 1.0)
            val dif = mat(); Core.subtract(v, up, dif); Core.multiply(dif, al, dif)
            val nx = mat(); Core.add(up, dif, nx)
            cur = nx
        }
        cur.copyTo(out)
    }
}

/**
 * Sequenza di fuoco. Ogni frame arriva con la sua distanza di fuoco in diottrie (add), subito ridotto a grigio
 * (pochi MB) così i JPEG a piena risoluzione non si accumulano. compute() allinea i frame a catena verso quello più
 * vicino (lo stesso usato come "sfondo" dal Composer), misura la nitidezza di ogni pixel in ogni frame e ne ricava,
 * con interpolazione parabolica sul picco, la distanza di fuoco del pixel. Ritorna la mappa "diottrie dietro il fuoco
 * del primo scatto" (positivo = sfondo) alla dimensione sz, raffinata con la foto a fuoco come guida.
 */
class FocusStack {
    private val grays = ArrayList<Mat>()
    private val ds = ArrayList<Float>()
    private var focusIdx = -1
    var meanConf = 0.0
        private set
    var failedAlign = 0
        private set

    @Synchronized fun count(): Int = grays.size

    @Synchronized fun add(jpeg: ByteArray, d: Float, isFocus: Boolean = false) {
        try {
            val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size, o)
            val lato = max(o.outWidth, o.outHeight)
            val flag = when {
                lato / 8 >= 900 -> Imgcodecs.IMREAD_REDUCED_GRAYSCALE_8
                lato / 4 >= 900 -> Imgcodecs.IMREAD_REDUCED_GRAYSCALE_4
                lato / 2 >= 900 -> Imgcodecs.IMREAD_REDUCED_GRAYSCALE_2
                else -> Imgcodecs.IMREAD_GRAYSCALE
            }
            val buf = Mat(1, jpeg.size, CvType.CV_8UC1); buf.put(0, 0, jpeg)
            val g = Imgcodecs.imdecode(buf, flag or Imgcodecs.IMREAD_IGNORE_ORIENTATION)
            buf.release()
            if (g.empty()) { g.release(); return }
            if (isFocus) focusIdx = grays.size
            grays.add(g); ds.add(d)
        } catch (t: Throwable) { /* frame perso: la sequenza resta valida con gli altri */ }
    }

    @Synchronized fun compute(sz: Size, guideSz: Mat): Mat? {
        if (grays.size < 6 || focusIdx < 0) return null
        val g0 = grays[0]
        val order = (grays.indices).filter { grays[it].cols() == g0.cols() && grays[it].rows() == g0.rows() }.sortedBy { ds[it] }
        val n = order.size
        if (n < 6 || focusIdx !in order) return null
        val kf = order.indexOf(focusIdx)
        val dF = ds[focusIdx].toDouble()
        val dArr = DoubleArray(n) { ds[order[it]].toDouble() }
        val sc = DF_LONG / max(g0.cols(), g0.rows()).toDouble()
        val wS = max(8, (g0.cols() * sc).roundToInt()); val hS = max(8, (g0.rows() * sc).roundToInt())
        val wSz = Size(wS.toDouble(), hS.toDouble())
        val frames = ArrayList<Mat>()
        val warped = ArrayList<Mat>()
        val res = Mat()
        try {
            for (i in order) {
                val r = Mat(); Imgproc.resize(grays[i], r, wSz, 0.0, 0.0, Imgproc.INTER_AREA)
                val f = Mat(); r.convertTo(f, CvType.CV_32F); r.release(); frames.add(f)
            }
            // 1) allineamento a catena verso l'ultimo frame (distanza minima = sfondo del Composer)
            val al = ArrayList<Mat>(n); for (k in 0 until n) al.add(frames[k])
            var eNext = edgeMag(frames[n - 1])
            var pNext = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
            failedAlign = 0
            for (k in n - 2 downTo 0) {
                val eK = edgeMag(frames[k])
                val w = eccStep(eNext, eK)
                val p = if (w != null) compose(w, pNext) else { failedAlign++; pNext }
                val wk = warpInv(frames[k], p, wSz); warped.add(wk); al[k] = wk
                eNext.release(); eNext = eK; pNext = p
            }
            eNext.release()
            if (failedAlign > n / 3) return null                       // troppi frame non allineati: meglio la stima dai bordi

            // 2) volume di nitidezza
            val np = wS * hS
            val vol = Array(n) { FloatArray(np) }
            for (k in 0 until n) { val sm = Mat(); sharpness(al[k], sm); sm.get(0, 0, vol[k]); sm.release() }

            // 3) picco per pixel, interpolazione parabolica (log) e affidabilità
            val mx = FloatArray(np)
            for (p in 0 until np) { var m = 0f; for (k in 0 until n) { val v = vol[k][p]; if (v > m) m = v }; mx[p] = m }
            val srt = mx.copyOf(); srt.sort()
            val med = max(srt[np / 2], 1e-3f)
            val dep = FloatArray(np); val cn = FloatArray(np)
            var sumC = 0.0
            for (p in 0 until np) {
                var best = 0; var bv = -1f; var sum = 0f
                for (k in 0 until n) { val v = vol[k][p]; sum += v; if (v > bv) { bv = v; best = k } }
                var kk = best.toDouble()
                if (best in 1 until n - 1) {
                    val y0 = ln(vol[best - 1][p] + 1e-3); val y1 = ln(bv + 1e-3); val y2 = ln(vol[best + 1][p] + 1e-3)
                    val den = y0 - 2 * y1 + y2
                    if (den < -1e-6) kk = best + (0.5 * (y0 - y2) / den).coerceIn(-1.0, 1.0)
                }
                kk = kk.coerceIn(0.0, (n - 1).toDouble())
                val i = floor(kk).toInt().coerceIn(0, n - 2)
                val d = dArr[i] + (kk - i).coerceIn(0.0, 1.0) * (dArr[i + 1] - dArr[i])
                dep[p] = (dF - d).toFloat()                              // positivo = dietro il fuoco
                val prom = ((bv / (sum / n + 1e-6f) - 1.5f) / 1.5f).coerceIn(0f, 1f)   // picco ben distinto dalla media
                val amp = (bv / (0.6f * med)).coerceIn(0f, 1f)                          // abbastanza texture sopra il rumore
                val c = prom * amp
                cn[p] = c * c
                sumC += cn[p]
            }
            meanConf = sumC / np

            // 4) regolarizzazione: filtro guidato pesato, buchi riempiti, bordi agganciati alla foto a fuoco
            scoped {
                val depM = mat(); depM.create(hS, wS, CvType.CV_32F); depM.put(0, 0, dep)
                val cnM = mat(); cnM.create(hS, wS, CvType.CV_32F); cnM.put(0, 0, cn)
                val gw = mat(); al[kf].convertTo(gw, CvType.CV_32F, 1.0 / 255.0, 0.0)
                val dw = mat(); Core.multiply(depM, cnM, dw)
                val num = mat(); guided(gw, dw, 10, 1e-3, num)
                val den = mat(); guided(gw, cnM, 10, 1e-3, den); Core.max(den, Scalar(0.0), den)
                val filled = mat(); pushPull(num, den, filled)
                val sm1 = mat(); guided(gw, filled, 6, 5e-4, sm1)
                val up = mat(); Imgproc.resize(sm1, up, sz, 0.0, 0.0, Imgproc.INTER_LINEAR)
                guided(guideSz, up, 8, 1e-3, res)
                clip(res, -20.0, 30.0)
            }
            return res
        } catch (t: Throwable) {
            res.release()
            return null
        } finally {
            for (m in warped) m.release()
            for (m in frames) m.release()
        }
    }

    @Synchronized fun release() {
        for (m in grays) m.release()
        grays.clear(); ds.clear(); focusIdx = -1
    }
}
