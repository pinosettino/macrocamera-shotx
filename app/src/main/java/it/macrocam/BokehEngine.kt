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

class SmartPatch(val x: Int, val y: Int, val w: Int, val h: Int, val alpha: ByteArray)

private class LvCache {
    var masks: List<Mat>? = null
    var tau = Double.NaN
    var fondo: Mat? = null          // grigi dello sfondo stimati dalla profondità (null: non richiesta)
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
    val mid = ArrayList<Mat>()         // livelli intermedi 1/4, 1/2, 3/4 (B,G,R per ciascuno), solo se c'è il pennello LIVELLO
    fun release() {
        aS.release(); ringS.release()
        for (m in bS) m.release(); for (m in fondoBlur) m.release(); for (m in mid) m.release()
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
    fun preparaAnelli(fr: Frame, mp: List<Mat>) {
        val lv = Mat(); mp[1].convertTo(lv, CvType.CV_32F, -4.0, 4.0)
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

    fun build(lv: Lv, sl: DoubleArray, anelli: Boolean = false): Frame {
        val fr = Frame(Mat())
        scoped {
            val wbg0 = mat(); sampleBand(lv.bg1, ws, hs, 0, 0, ws, hs, wbg0)
            val fdL: Mat? = lv.fd?.let { val x = mat(); sampleBand(it, ws, hs, 0, 0, ws, hs, x); x }
            // sorgente della sfocatura: lo sfondo più la zona ricostruita sotto i livelli davanti, senza la fascia di bordo (dove il colore del soggetto sbava)
            val wbgSrc = mat(); if (fdL != null) Core.max(wbg0, fdL, wbgSrc) else wbg0.copyTo(wbgSrc)
            val wbg = mat(); Imgproc.erode(wbgSrc, wbg, track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(5.0, 5.0))))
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
    fun warpFocus(dst: Mat) { warpBand(fuoco, wm, 1.0, 0, 0, W, H, dst, Imgproc.INTER_LINEAR) }

    fun renderBand(fr: Frame, lv: Lv, x0: Int, y0: Int, bandW: Int, bandH: Int, out: Mat, anelli: Boolean = false) {
        scoped {
            val fb = mat(); warpBand(fuoco, wm, 1.0, x0, y0, bandW, bandH, fb, Imgproc.INTER_LANCZOS4)
            val fch = ArrayList<Mat>(); Core.split(fb, fch); fch.forEach { track(it) }
            fun banda(src: Mat): Mat { val x = mat(); sampleBand(src, W, H, x0, y0, bandW, bandH, x); return x }
            // Livello continuo L dei livelli dietro (0 = nitido ... 3 = sfocatura massima). Il peso di ogni livello è una "tenda"
            // centrata sul suo numero (somma sempre 1): con confini condivisi la transizione attraversa i livelli intermedi.
            val lev = banda(lv.scene)
            val w = Array(NB + 1) { n ->
                val d = mat()
                Core.absdiff(lev, Scalar(n.toDouble()), d)
                d.convertTo(d, CvType.CV_32F, -1.0, 1.0)
                clip(d, 0.0, 1.0); d
            }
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
                val acc = mat(); Core.multiply(s0, w[0], acc)
                for (n in 1..NB) {
                    val b = banda(fr.mid[(n - 1) * 3 + c])
                    val t = mat(); Core.multiply(b, w[n], t); Core.add(acc, t, acc)
                }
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

// ---------------------------------------------------------------------------------------------
// Interfaccia per l'Activity
// ---------------------------------------------------------------------------------------------
/** Percorso del file di MiDaS, preparato dall'Activity (copiato dagli assets). */
object ModelloProfondita { @Volatile var path: String? = null }

private fun ell(n: Int): Mat = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(n.toDouble(), n.toDouble()))

/**
 * Maschera di partenza con GrabCut: la nitidezza misurata (T) dà i semi, i colori e i contorni decidono il resto,
 * comprese le zone lisce senza texture (unghia, pelle, muri). Ritorna alpha 0..1 (1 = soggetto a fuoco) o null.
 */
private fun grabAlpha(img: Mat, s: Mat, tau: Double): Mat? {
    val out = Mat()
    var ok = false
    scoped {
        val a = track(alphaWork(s, tau, 1.0))
        val rows = s.rows(); val cols = s.cols()
        val k = track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(7.0, 7.0)))
        val fgB = mat(); Core.compare(a, Scalar(0.9), fgB, Core.CMP_GT)
        val fgE = mat(); Imgproc.erode(fgB, fgE, k)                              // soggetto sicuro: molto nitido
        val misurato = mat(); Core.compare(s, Scalar(98.0), misurato, Core.CMP_LT)
        val bgA = mat(); Core.compare(a, Scalar(0.05), bgA, Core.CMP_LT)
        val bgB = mat(); Core.bitwise_and(bgA, misurato, bgB)
        val bgE = mat(); Imgproc.erode(bgB, bgE, k)                              // sfondo sicuro: sfocato e con texture
        if (Core.countNonZero(fgE) >= 200 && Core.countNonZero(bgE) >= 200) {
            val m0 = track(Mat(rows, cols, CvType.CV_8U, Scalar(2.0)))           // 2 = probabile sfondo
            val a5 = mat(); Core.compare(a, Scalar(0.5), a5, Core.CMP_GT)
            m0.setTo(Scalar(3.0), a5)                                            // 3 = probabile soggetto
            m0.setTo(Scalar(0.0), bgE); m0.setTo(Scalar(1.0), fgE)               // 0 sfondo, 1 soggetto
            val ds = minOf(1.0, 400.0 / max(rows, cols))
            val imgS = mat(); Imgproc.resize(img, imgS, Size(0.0, 0.0), ds, ds, Imgproc.INTER_AREA)
            val mS = mat(); Imgproc.resize(m0, mS, imgS.size(), 0.0, 0.0, Imgproc.INTER_NEAREST)
            Imgproc.grabCut(imgS, mS, Rect(), track(Mat()), track(Mat()), 4, Imgproc.GC_INIT_WITH_MASK)
            val f1 = mat(); Core.compare(mS, Scalar(1.0), f1, Core.CMP_EQ)
            val f3 = mat(); Core.compare(mS, Scalar(3.0), f3, Core.CMP_EQ)
            val fg8 = mat(); Core.bitwise_or(f1, f3, fg8)
            val fgf = mat(); fg8.convertTo(fgf, CvType.CV_32F, 1.0 / 255.0, 0.0)
            val up = mat(); Imgproc.resize(fgf, up, Size(cols.toDouble(), rows.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            val gr = mat(); Imgproc.cvtColor(img, gr, Imgproc.COLOR_BGR2GRAY)
            val g01 = mat(); gr.convertTo(g01, CvType.CV_32F, 1.0 / 255.0, 0.0)
            guided(g01, up, 4, 1e-3, out)                                        // riporta il bordo sul contorno vero
            clip(out, 0.0, 1.0)
            ok = true
        }
    }
    if (!ok) { out.release(); return null }
    return out
}

class BokehJob(private val focusJpeg: ByteArray, private val bgJpeg: ByteArray) {
    var failReason = ""
        private set
    private var pf: Mat? = null
    private var pb: Mat? = null
    private var wPrev = DoubleArray(6)
    private var sMap: Mat? = null
    private var imgWork: Mat? = null                      // foto a fuoco allineata, alla risoluzione della mappa
    private var gcAlpha: Mat? = null                      // ultima maschera GrabCut
    private var gcTau = Double.NaN                        // T (quantizzato) a cui si riferisce
    private var sbFrac = 0.006
    private var comp: Composer? = null

    /** Sfocatura gaussiana aggiuntiva (frazione del lato lungo) per la posizione b del cursore.
     *  Ampiezza FISSA, indipendente da quanto la seconda foto risulti sfocata: così il cursore ha sempre un effetto visibile. */
    /** Cursore M0 (0..1) -> sigma di sfumatura del contorno del soggetto (px di lavoro). Quadratico: più fine vicino a 0. */
    private fun edge0Sigma(v: Double): Double = 1.0 + EDGE0_MAX * v * v

    /** Maschera di partenza: GrabCut (calcolato solo quando T cambia, poi in cache); se non riesce, la sola nitidezza. */
    private fun alphaGrab(s: Mat, tau: Double, edge: Double): Mat {
        val tq = Math.round(tau * 20.0) / 20.0
        val img = imgWork
        if (img != null && gcTau != tq) {
            val g = try { grabAlpha(img, s, tq) } catch (t: Throwable) { android.util.Log.e("Bokeh", "grabCut", t); null }
            gcAlpha?.release(); gcAlpha = g; gcTau = tq
        }
        val base = gcAlpha ?: return alphaWork(s, tau, edge)
        val out = Mat(); blur(base, out, edge); clip(out, 0.0, 1.0)
        return out
    }

    // Cache delle 6 maschere dei livelli: dopo un nuovo tratto si applica solo quel tratto, non si rifanno tutti da capo.
    @Volatile var ringCount = -1                      // luci rilevate nell'ultima anteprima con gli anelli
    private val lvView = LvCache()                    // maschere per livello a bordo quasi netto: la sfumatura M si aggiunge dopo (ammorbidisci)

    /**
     * Due mappe: [0] maschera 0/1 (1 = livello 1, 0 = livello 2, l'inverso), [1] profondità dipinta (bianco 1 = nitido,
     * nero 0 = massima sfocatura). Partenza: soggetto stimato (T) bianco, resto nero. Copie: chi le riceve le rilascia.
     */
    private fun makeAssign(s: Mat, tau: Double, strokes: List<FloatArray>?): List<Mat> {
        val cache = lvView
        val tq = Math.round(tau * 20.0) / 20.0
        val st = strokes.orEmpty()
        var cur = cache.masks
        val valida = cur != null && cache.tau == tq && cache.applied.size <= st.size &&
            cache.applied.indices.all { cache.applied[it] === st[it] }
        if (!valida) {
            cur?.forEach { it.release() }
            cache.fondo?.release(); cache.fondo = null
            val aw = alphaGrab(s, tau, 1.0)
            val mask = Mat(); Imgproc.threshold(aw, mask, 0.5, 1.0, Imgproc.THRESH_BINARY)
            val depth = Mat(); aw.convertTo(depth, CvType.CV_32F); aw.release(); clip(depth, 0.0, 1.0)
            cur = listOf(mask, depth)
            cache.masks = cur; cache.tau = tq; cache.applied.clear()
        }
        val m = cur!!
        try {
            for (i in cache.applied.size until st.size) { applicaConProfondita(cache, m, st[i]); cache.applied.add(st[i]) }
        } catch (t: Throwable) {
            m.forEach { it.release() }; cache.masks = null; cache.applied.clear()      // cache incoerente: si rifà da capo
            throw t
        }
        return m.map { it.clone() }
    }

    /** Profondità -> scena continua 0 (nitido) .. 4 (massima sfocatura), con il bordo ammorbidito da M. */
    private fun ammorbidisci(raw: List<Mat>, lm: DoubleArray): Lv {
        val lev = Mat(); raw[1].convertTo(lev, CvType.CV_32F, -4.0, 4.0)
        val tot = edge0Sigma(lm[2].coerceIn(0.0, 1.0))
        val scene = Mat(); blurWide(lev, scene, Math.sqrt(max(0.0, tot * tot - 1.0))); clip(scene, 0.0, 4.0)
        lev.release()
        val bg1 = Mat(); scene.copyTo(bg1); clip(bg1, 0.0, 1.0)
        return Lv(bg1, scene, null, null, null, null, null)
    }

    /**
     * Lazo [700, 0, u, v, ...]: il contorno grossolano tracciato col dito (GrabCut: fuori = sfondo, il centro = soggetto,
     * la fascia lungo il bordo la decidono colori e contorni). Sostituisce la maschera: dentro bianco, fuori nero.
     */
    private fun lazo(mask: Mat, depth: Mat, st: FloatArray) {
        val img = imgWork ?: return
        if (st.size < 8) return
        scoped {
            val ds = minOf(1.0, 500.0 / max(img.rows(), img.cols()))
            val imgS = mat(); Imgproc.resize(img, imgS, Size(0.0, 0.0), ds, ds, Imgproc.INTER_AREA)
            val punti = Array((st.size - 2) / 2) { Point(st[2 + 2 * it].toDouble() * imgS.cols(), st[3 + 2 * it].toDouble() * imgS.rows()) }
            val poli = track(MatOfPoint(*punti))
            val dentro = track(Mat.zeros(imgS.rows(), imgS.cols(), CvType.CV_8U))
            Imgproc.fillPoly(dentro, listOf(poli), Scalar(255.0))
            val largo = mat(); Imgproc.dilate(dentro, largo, track(ell(11)))
            val centro = mat(); Imgproc.erode(dentro, centro, track(ell(61)))
            val g = track(Mat.zeros(imgS.rows(), imgS.cols(), CvType.CV_8U))       // 0 = sfondo sicuro
            g.setTo(Scalar(2.0), largo); g.setTo(Scalar(3.0), dentro); g.setTo(Scalar(1.0), centro)
            val sfondo = mat(); Core.compare(g, Scalar(0.0), sfondo, Core.CMP_EQ)
            if (Core.countNonZero(dentro) < 100 || Core.countNonZero(sfondo) < 100) {
                fillNote = "Lazo: contorno troppo piccolo o troppo grande"
                return@scoped
            }
            Imgproc.grabCut(imgS, g, Rect(), track(Mat()), track(Mat()), 6, Imgproc.GC_INIT_WITH_MASK)
            val s1 = mat(); Core.compare(g, Scalar(1.0), s1, Core.CMP_EQ)
            val s3 = mat(); Core.compare(g, Scalar(3.0), s3, Core.CMP_EQ)
            val fg = mat(); Core.bitwise_or(s1, s3, fg)
            val p = mat(); fg.convertTo(p, CvType.CV_32F, 1.0 / 255.0, 0.0)
            val up = mat(); Imgproc.resize(p, up, mask.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
            val gr = mat(); Imgproc.cvtColor(img, gr, Imgproc.COLOR_BGR2GRAY)
            val g01 = mat(); gr.convertTo(g01, CvType.CV_32F, 1.0 / 255.0, 0.0)
            val fine = mat(); guided(g01, up, 4, 1e-3, fine)
            Imgproc.threshold(fine, mask, 0.5, 1.0, Imgproc.THRESH_BINARY)
        }
    }

    /**
     * Ritocco locale [701 o 702, 0, u, v, ...]: ricalcola il bordo solo dentro il giro, alla risoluzione di lavoro,
     * imparando i colori da ciò che sta attorno. 701 (Lazo+) può solo aggiungere, 702 (Lazo−) può solo togliere.
     */
    private fun ritocco(mask: Mat, depth: Mat, st: FloatArray, aggiungi: Boolean) {
        val img = imgWork ?: return
        if (st.size < 8) return
        scoped {
            val punti = Array((st.size - 2) / 2) { Point(st[2 + 2 * it].toDouble() * mask.cols(), st[3 + 2 * it].toDouble() * mask.rows()) }
            val poli = track(MatOfPoint(*punti))
            val box = Imgproc.boundingRect(poli)
            val margine = max(24, (0.35 * max(box.width, box.height)).toInt())
            val x0 = max(0, box.x - margine); val y0 = max(0, box.y - margine)
            val x1 = minOf(mask.cols(), box.x + box.width + margine); val y1 = minOf(mask.rows(), box.y + box.height + margine)
            if (x1 - x0 < 8 || y1 - y0 < 8) return@scoped
            val zona = Rect(x0, y0, x1 - x0, y1 - y0)
            val intero = track(Mat.zeros(mask.rows(), mask.cols(), CvType.CV_8U))
            Imgproc.fillPoly(intero, listOf(poli), Scalar(255.0))
            val dentro = track(intero.submat(zona))
            val cur = track(mask.submat(zona))
            val scelto = mat(); Core.compare(cur, Scalar(0.5), scelto, Core.CMP_GT)
            val g = track(Mat.zeros(zona.height, zona.width, CvType.CV_8U))       // fuori dal giro: certo (0 o 1)
            g.setTo(Scalar(1.0), scelto)
            g.setTo(Scalar(if (aggiungi) 3.0 else 2.0), dentro)                   // dentro: probabile
            val certo = mat(); Core.compare(g, Scalar(if (aggiungi) 0.0 else 1.0), certo, Core.CMP_EQ)
            val ris = mat()
            if (Core.countNonZero(certo) < 50) {
                // niente attorno da cui imparare: si riempie (o si svuota) esattamente il giro
                dentro.copyTo(ris)
                if (!aggiungi) Core.bitwise_not(ris, ris)
            } else {
                Imgproc.grabCut(track(img.submat(zona)), g, Rect(), track(Mat()), track(Mat()), 5, Imgproc.GC_INIT_WITH_MASK)
                val s1 = mat(); Core.compare(g, Scalar(1.0), s1, Core.CMP_EQ)
                val s3 = mat(); Core.compare(g, Scalar(3.0), s3, Core.CMP_EQ)
                Core.bitwise_or(s1, s3, ris)
            }
            val nuovo = mat(); ris.convertTo(nuovo, CvType.CV_32F, 1.0 / 255.0, 0.0)
            val prima = mat(); cur.copyTo(prima)
            val unito = mat()
            if (aggiungi) Core.max(cur, nuovo, unito) else Core.min(cur, nuovo, unito)
            unito.copyTo(cur, dentro)                                             // fuori dal giro non si tocca nulla
            val cambiato = mat(); Core.absdiff(cur, prima, cambiato)
            mescola(track(depth.submat(zona)), cambiato, if (aggiungi) 1.0 else 0.0)
        }
    }

    /** v = a*tone + (1-a)*v */
    private fun mescola(v: Mat, a: Mat, tone: Double) {
        scoped {
            val d = mat(); v.convertTo(d, CvType.CV_32F, -1.0, tone)
            Core.multiply(d, a, d); Core.add(v, d, v)
        }
    }

    private var disp: Mat? = null                         // mappa di MiDaS (valori alti = vicino), calcolata una volta sola

    /**
     * Stima la profondità (codice 800) e, dopo, la mantiene: ciò che un ritocco fa uscire dalla maschera prende la
     * profondità stimata in quel punto, ciò che entra diventa bianco. Il resto dello sfondo non cambia.
     */
    private fun applicaConProfondita(cache: LvCache, m: List<Mat>, st: FloatArray) {
        val code = st[0].toInt()
        val mask = m[0]; val depth = m[1]
        if (code == 800) {
            val g = try { grigiDaProfondita(mask) } catch (t: Throwable) {
                android.util.Log.e("Bokeh", "profondità", t); fillNote = "Depth: ${t.message ?: t.javaClass.simpleName}"; return
            }
            cache.fondo?.release(); cache.fondo = g
            scoped {
                val fuori = mat(); Core.compare(mask, Scalar(0.5), fuori, Core.CMP_LE)
                depth.setTo(Scalar(1.0)); g.copyTo(depth, fuori)
            }
            return
        }
        val maschera = code == 1 || code == -1 || code == 21 || code == -21 || code in 700..702
        if (!maschera) { applicaTratto(m, st, STROKE_SOFT); return }
        scoped {
            val prima = mat(); mask.copyTo(prima)
            applicaTratto(m, st, STROKE_SOFT)
            val era = mat(); Core.compare(prima, Scalar(0.5), era, Core.CMP_GT)
            val ora = mat(); Core.compare(mask, Scalar(0.5), ora, Core.CMP_GT)
            val no = mat(); Core.bitwise_not(ora, no)
            val uscito = mat(); Core.bitwise_and(era, no, uscito)
            val non = mat(); Core.bitwise_not(era, non)
            val entrato = mat(); Core.bitwise_and(ora, non, entrato)
            depth.setTo(Scalar(1.0), entrato)
            val f = cache.fondo
            if (f != null) f.copyTo(depth, uscito) else depth.setTo(Scalar(0.0), uscito)
        }
    }

    /** MiDaS small con il modulo dnn di OpenCV. */
    private fun calcolaDisparita(img: Mat): Mat {
        val path = ModelloProfondita.path ?: throw IllegalStateException("modello mancante")
        val out = Mat()
        scoped {
            val rgb = mat(); Imgproc.cvtColor(img, rgb, Imgproc.COLOR_BGR2RGB)
            val small = mat(); Imgproc.resize(rgb, small, Size(256.0, 256.0), 0.0, 0.0, Imgproc.INTER_CUBIC)
            val f = mat(); small.convertTo(f, CvType.CV_32FC3, 1.0 / 255.0, 0.0)
            Core.subtract(f, Scalar(0.485, 0.456, 0.406), f)
            Core.divide(f, Scalar(0.229, 0.224, 0.225), f)
            val net = org.opencv.dnn.Dnn.readNetFromONNX(path)
            net.setInput(track(org.opencv.dnn.Dnn.blobFromImage(f)))
            val y = track(net.forward())
            val piana = track(y.reshape(1, intArrayOf(256, 256)))
            Imgproc.resize(piana, out, img.size(), 0.0, 0.0, Imgproc.INTER_CUBIC)
        }
        return out
    }

    /** Sfondo in grigi: 0 = il più lontano, 0.75 = il più vicino (mai bianco, riservato al soggetto). */
    private fun grigiDaProfondita(mask: Mat): Mat {
        val img = imgWork ?: throw IllegalStateException("immagine mancante")
        val d = disp ?: calcolaDisparita(img).also { disp = it }
        val out = Mat()
        scoped {
            val dentro = mat(); Core.compare(mask, Scalar(0.5), dentro, Core.CMP_GT)
            // attorno al soggetto la mappa "sbava": nella fascia esterna si usa la profondità dello sfondo vicino
            val largo = mat(); Imgproc.dilate(dentro, largo, track(ell(21)))
            val fuori = mat(); Core.bitwise_not(largo, fuori)
            val peso = mat(); fuori.convertTo(peso, CvType.CV_32F, 1.0 / 255.0, 0.0)
            val num = mat(); Core.multiply(d, peso, num); blur(num, num, 25.0)
            val den = mat(); blur(peso, den, 25.0); Core.add(den, Scalar(1e-4), den)
            val pieno = mat(); Core.divide(num, den, pieno)
            val soloMaschera = mat(); Core.bitwise_not(dentro, soloMaschera)
            val fascia = mat(); Core.bitwise_and(largo, soloMaschera, fascia)
            val c = mat(); d.copyTo(c); pieno.copyTo(c, fascia)
            // scala sulle sole distanze dello sfondo (percentili 3 e 97)
            val n = c.rows() * c.cols()
            val v = FloatArray(n); c.get(0, 0, v)
            val m = ByteArray(n); dentro.get(0, 0, m)
            val bg = FloatArray(n - Core.countNonZero(dentro))
            var j = 0
            for (i in 0 until n) if (m[i].toInt() == 0 && j < bg.size) bg[j++] = v[i]
            bg.sort()
            if (bg.size < 100) throw IllegalStateException("la maschera copre tutta la foto")
            val lo = bg[(bg.size * 3L / 100).toInt()]; val hi = bg[(bg.size * 97L / 100).toInt()]
            val span = max(1e-3, (hi - lo).toDouble()).toFloat()
            val g = FloatArray(n) { 0.75f * Math.pow(((v[it] - lo) / span).coerceIn(0f, 1f).toDouble(), 0.7).toFloat() }
            out.create(c.rows(), c.cols(), CvType.CV_32F); out.put(0, 0, g)
            blur(out, out, 2.0)
        }
        return out
    }

    /**
     * Codici: ±1 (±21 smart) maschera; 500/501/502 pennello grigio limitato a maschera / inversa / libero
     * [codice, raggio, tono, morbidezza, punti...]; 600 doppio tap [600, u, v]; 410/411 luci.
     */
    private fun applicaTratto(m: List<Mat>, st: FloatArray, sg: Double) {
        val code = st[0].toInt()
        val mask = m[0]; val depth = m[1]
        if (code == 700) { lazo(mask, depth, st); return }
        if (code == 701 || code == 702) { ritocco(mask, depth, st, code == 701); return }
        if (code == 600) {                                  // doppio tap: livello 1 tutto bianco, livello 2 tutto nero
            val x = (st[1] * mask.cols()).toInt().coerceIn(0, mask.cols() - 1)
            val y = (st[2] * mask.rows()).toInt().coerceIn(0, mask.rows() - 1)
            val uno = mask.get(y, x)[0] > 0.5
            scoped {
                val sel = mat(); Core.compare(mask, Scalar(0.5), sel, if (uno) Core.CMP_GT else Core.CMP_LE)
                depth.setTo(Scalar(if (uno) 1.0 else 0.0), sel)
            }
            return
        }
        if (code in 500..502) {
            if (st.size < 6) return
            scoped {
                val a = track(Mat.zeros(mask.rows(), mask.cols(), CvType.CV_32F))
                val rad = st[1] * max(mask.cols(), mask.rows()).toDouble()
                stamp(a, st, 4, st[1], sg + st[3] * 0.6 * rad, 1.0)
                if (code == 500) Core.multiply(a, mask, a)
                if (code == 501) { val inv = mat(); mask.convertTo(inv, CvType.CV_32F, -1.0, 1.0); Core.multiply(a, inv, a) }
                mescola(depth, a, st[2].toDouble())
            }
            return
        }
        val ac = abs(code); val smart = ac == 21
        if ((ac != 1 && ac != 21) || st.size < (if (smart) 5 else 4)) return
        val v = if (code > 0) 1.0 else 0.0
        scoped {
            val prima = mat(); mask.copyTo(prima)
            val im = imgWork
            if (smart && im != null) stampSmart(mask, im, st, 3, st[1], sg, v, st[2].toDouble()) else stamp(mask, st, 2, st[1], sg, v)
            // ciò che entra nel livello 1 diventa bianco, ciò che ne esce diventa nero
            val diff = mat(); Core.absdiff(mask, prima, diff)
            mescola(depth, diff, v)
        }
    }

    /**
     * Pennello intelligente: dentro il disco del pennello prende solo i pixel simili al colore sotto il dito
     * (distanza Lab) e collegati al punto toccato, così il tratto si ferma sui contorni netti.
     */
    private fun stampSmart(dst: Mat, img: Mat, st: FloatArray, first: Int, radFrac: Float, sg: Double, value: Double, tol: Double = SNAP_TOL) {
        val wpx = dst.cols(); val hpx = dst.rows()
        if (img.cols() != wpx || img.rows() != hpx) { stamp(dst, st, first, radFrac, sg, value); return }
        val rad = max(2.0, radFrac.toDouble() * max(wpx, hpx))
        val pts = ArrayList<DoubleArray>()
        var i = first
        while (i + 1 < st.size) { pts.add(doubleArrayOf(st[i] * wpx.toDouble(), st[i + 1] * hpx.toDouble())); i += 2 }
        if (pts.isEmpty()) return
        val bx0 = pts.minOf { it[0] }; val bx1 = pts.maxOf { it[0] }; val by0 = pts.minOf { it[1] }; val by1 = pts.maxOf { it[1] }
        val rx0 = max(0, (bx0 - rad).toInt() - 3); val ry0 = max(0, (by0 - rad).toInt() - 3)
        val rx1 = minOf(wpx, (bx1 + rad).toInt() + 4); val ry1 = minOf(hpx, (by1 + rad).toInt() + 4)
        if (rx1 - rx0 < 4 || ry1 - ry0 < 4) return
        val rect = Rect(rx0, ry0, rx1 - rx0, ry1 - ry0)
        scoped {
            val lab8 = mat(); Imgproc.cvtColor(track(img.submat(rect)), lab8, Imgproc.COLOR_BGR2Lab)
            val lab = mat(); lab8.convertTo(lab, CvType.CV_32FC3)
            val region = track(Mat.zeros(rect.height, rect.width, CvType.CV_8U))
            var ref: DoubleArray? = null
            fun campiona(px: Double, py: Double) {
                val cx = px - rx0; val cy = py - ry0
                val wx0 = max(0, floor(cx - rad).toInt()); val wy0 = max(0, floor(cy - rad).toInt())
                val wx1 = minOf(rect.width, ceil(cx + rad).toInt() + 1); val wy1 = minOf(rect.height, ceil(cy + rad).toInt() + 1)
                if (wx1 - wx0 < 2 || wy1 - wy0 < 2) return
                val win = Rect(wx0, wy0, wx1 - wx0, wy1 - wy0)
                // colore sotto il dito: media 5x5 al centro, poi media mobile lungo il tratto
                val c0x = max(0, cx.toInt() - 2); val c0y = max(0, cy.toInt() - 2)
                val mc = Core.mean(track(lab.submat(Rect(c0x, c0y, minOf(5, rect.width - c0x), minOf(5, rect.height - c0y))))).`val`
                val r0 = ref
                // Il riferimento nasce dal primo punto e si adatta solo a variazioni lente (ombre, sfumature):
                // se il dito passa su un'altra zona, il riferimento non la "impara" e quella zona non viene dipinta.
                val nr = if (r0 == null) doubleArrayOf(mc[0], mc[1], mc[2]) else {
                    val d = Math.sqrt((mc[0] - r0[0]) * (mc[0] - r0[0]) + (mc[1] - r0[1]) * (mc[1] - r0[1]) + (mc[2] - r0[2]) * (mc[2] - r0[2]))
                    if (d <= tol * 0.5) doubleArrayOf(0.9 * r0[0] + 0.1 * mc[0], 0.9 * r0[1] + 0.1 * mc[1], 0.9 * r0[2] + 0.1 * mc[2]) else r0
                }
                ref = nr
                val diff = mat(); Core.absdiff(track(lab.submat(win)), Scalar(nr[0], nr[1], nr[2]), diff)
                val sq = mat(); Core.multiply(diff, diff, sq)
                val ch = ArrayList<Mat>(); Core.split(sq, ch); ch.forEach { track(it) }
                val d2 = mat(); Core.add(ch[0], ch[1], d2); Core.add(d2, ch[2], d2)
                val ok = mat(); Core.compare(d2, Scalar(tol * tol), ok, Core.CMP_LE)
                val disc = track(Mat.zeros(win.height, win.width, CvType.CV_8U))
                Imgproc.circle(disc, Point(cx - wx0, cy - wy0), rad.roundToInt(), Scalar(255.0), -1)
                val sel = mat(); Core.bitwise_and(ok, disc, sel)
                val lbl = mat(); Imgproc.connectedComponents(sel, lbl, 8, CvType.CV_32S)
                val lab0 = lbl.get((cy - wy0).toInt().coerceIn(0, win.height - 1), (cx - wx0).toInt().coerceIn(0, win.width - 1))[0]
                if (lab0 > 0) {                                  // solo la parte connessa al punto sotto il dito
                    val keep = mat(); Core.compare(lbl, Scalar(lab0), keep, Core.CMP_EQ)
                    val rw = track(region.submat(win)); Core.bitwise_or(rw, keep, rw)
                }
            }
            val passo = max(1.0, rad * 0.5)
            var pa: DoubleArray? = null
            for (p in pts) {
                val q = pa
                if (q != null) {
                    val n = max(1, ceil(Math.hypot(p[0] - q[0], p[1] - q[1]) / passo).toInt())
                    for (j in 1..n) campiona(q[0] + (p[0] - q[0]) * j / n, q[1] + (p[1] - q[1]) * j / n)
                } else campiona(p[0], p[1])
                pa = p
            }
            val rf = mat(); region.convertTo(rf, CvType.CV_32F, 1.0 / 255.0, 0.0)
            val sm = mat(); blur(rf, sm, minOf(sg, 1.5))
            val sub = track(dst.submat(rect))
            val inv = mat(); sm.convertTo(inv, CvType.CV_32F, -1.0, 1.0)
            Core.multiply(sub, inv, sub)
            if (value > 0.0) { val v = mat(); sm.convertTo(v, CvType.CV_32F, value, 0.0); Core.add(sub, v, sub) }
        }
    }

    /** Anteprima in diretta del tratto SMART in corso: stessa funzione del risultato finale, su una maschera vuota. */
    fun smartPreview(st: FloatArray): SmartPatch? {
        val im = imgWork ?: return null
        if (st.size < 5) return null
        val wpx = im.cols(); val hpx = im.rows()
        val d = Mat.zeros(hpx, wpx, CvType.CV_32F)
        try {
            stampSmart(d, im, st, 3, st[1], 1.0, 1.0, st[2].toDouble())
            val rad = max(2.0, st[1].toDouble() * max(wpx, hpx))
            var x0 = Double.MAX_VALUE; var y0 = Double.MAX_VALUE; var x1 = -Double.MAX_VALUE; var y1 = -Double.MAX_VALUE
            var i = 3
            while (i + 1 < st.size) {
                val px = st[i] * wpx.toDouble(); val py = st[i + 1] * hpx.toDouble()
                x0 = minOf(x0, px); x1 = maxOf(x1, px); y0 = minOf(y0, py); y1 = maxOf(y1, py); i += 2
            }
            val rx0 = max(0, (x0 - rad).toInt() - 4); val ry0 = max(0, (y0 - rad).toInt() - 4)
            val rx1 = minOf(wpx, (x1 + rad).toInt() + 5); val ry1 = minOf(hpx, (y1 + rad).toInt() + 5)
            if (rx1 - rx0 < 2 || ry1 - ry0 < 2) return null
            val sub = d.submat(Rect(rx0, ry0, rx1 - rx0, ry1 - ry0))
            val u8 = Mat(); sub.convertTo(u8, CvType.CV_8U, 255.0, 0.0)
            val bytes = ByteArray(u8.total().toInt()); u8.get(0, 0, bytes)
            u8.release(); sub.release()
            return SmartPatch(rx0, ry0, rx1 - rx0, ry1 - ry0, bytes)
        } finally { d.release() }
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
            val s = computeSMap(fw)
            sMap = s
            imgWork = Mat().also { Imgproc.resize(fw, it, Size(s.cols().toDouble(), s.rows().toDouble()), 0.0, 0.0, Imgproc.INTER_AREA) }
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
    @Volatile var lastCircles: FloatArray? = null         // luci attive (cx, cy, r nella foto a fuoco), per mostrarle nella modalità LUCI

    fun layers(tau: Double, strokes: List<FloatArray>?, pair: Int, lights: Boolean = false, ringSens: Double = RING_SENS): Array<Bitmap?>? {
        val c = comp ?: return null
        val s = sMap ?: return null
        val m = makeAssign(s, tau, strokes)
        val res = arrayOfNulls<Bitmap>(4)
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
                // pair = bersaglio del pennello grigio: 0 maschera, 1 inversa, 2 libero
                if (pair == 0) { val inv = mat(); m[0].convertTo(inv, CvType.CV_32F, -1.0, 1.0); res[1] = maschera(inv) }
                if (pair == 1) res[1] = maschera(m[0])
                res[2] = maschera(m[0])
                val g8 = mat(); m[1].convertTo(g8, CvType.CV_8U, 255.0, 0.0)
                val pieno = track(Mat(g8.rows(), g8.cols(), CvType.CV_8U, Scalar(255.0)))
                val q = mat(); Core.merge(listOf(g8, g8, g8, pieno), q)
                res[3] = bmp(q)
            }
        } finally { m.forEach { it.release() } }
        if (lights) {
            c.ringSens = ringSens
            val l = c.lightList(strokes)
            lastCircles = FloatArray(l.size * 3) { val k = it / 3; when (it % 3) { 0 -> l[k][0].toFloat(); 1 -> l[k][1].toFloat(); else -> l[k][2].toFloat() } }
        } else lastCircles = null
        return res
    }

    /** Anteprima a ~1000 px. Il Bitmap è nell'orientamento del sensore: l'Activity lo ruota come già fa per la miniatura. */
    fun preview(tau: Double, lvB: DoubleArray, lvM: DoubleArray, strokes: List<FloatArray>? = null, rings: Boolean = false, ringSens: Double = RING_SENS): Bitmap? {
        val c = comp ?: return null
        val s = sMap ?: return null
        c.ringSens = ringSens
        if (rings) { c.active = c.lightList(strokes); ringCount = c.numCircles() }
        val raw = makeAssign(s, tau, strokes)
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
            Imgproc.cvtColor(out, rgba, Imgproc.COLOR_BGR2RGBA)
            val bmp = Bitmap.createBitmap(c.W, c.H, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(rgba, bmp)
            return bmp
        } finally {
            fr?.release(); raw.forEach { it.release() }; lvs?.release(); out.release(); rgba.release()
        }
    }

    /** Elaborazione finale a piena risoluzione, a bande. Ritorna i byte del JPEG (EXIF della foto a fuoco copiato) o null. */
    fun renderFinal(tau: Double, lvB: DoubleArray, lvM: DoubleArray, strokes: List<FloatArray>? = null,
                    rings: Boolean = false, ringSens: Double = RING_SENS): ByteArray? {
        val s = sMap ?: return null
        val p = pb ?: return null
        var f: Mat? = null; var g: Mat? = null; var c: Composer? = null
        var raw: List<Mat>? = null; var lvs: Lv? = null; var fr: Frame? = null; var out: Mat? = null
        try {
            f = decode(focusJpeg, 1); g = decode(bgJpeg, 1)
            if (f.empty() || g.empty()) { failReason = "memoria insufficiente"; return null }
            val rx = f.cols().toDouble() / p.cols(); val ry = f.rows().toDouble() / p.rows()
            val wF = doubleArrayOf(wPrev[0], wPrev[1], wPrev[2] * rx, wPrev[3], wPrev[4], wPrev[5] * ry)
            c = Composer(f, g, wF, sbFrac)
            c.ringSens = ringSens
            if (rings) c.active = c.lightList(strokes)
            val rw = makeAssign(s, tau, strokes); raw = rw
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
            val enc = MatOfByte()
            Imgcodecs.imencode(".jpg", out, enc, MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 95))
            val bytes = enc.toArray(); enc.release()
            return copyExif(focusJpeg, bytes)
        } catch (t: Throwable) {
            failReason = t.message ?: t.javaClass.simpleName
            return null
        } finally {
            fr?.release(); raw?.forEach { it.release() }; lvs?.release(); out?.release(); c?.release(); f?.release(); g?.release()
        }
    }

    fun release() {
        comp?.release(); comp = null
        pf?.release(); pf = null
        pb?.release(); pb = null
        sMap?.release(); sMap = null
        imgWork?.release(); imgWork = null
        gcAlpha?.release(); gcAlpha = null
        for (cch in listOf(lvView)) { cch.masks?.forEach { it.release() }; cch.masks = null; cch.fondo?.release(); cch.fondo = null; cch.applied.clear() }
        disp?.release(); disp = null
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
