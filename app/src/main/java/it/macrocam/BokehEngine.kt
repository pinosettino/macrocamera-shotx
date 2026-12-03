package it.macrocam

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfInt
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import kotlin.math.abs
import kotlin.math.atan2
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
 * tau: tolleranza T (valore reale, consigliato 0.5..3.5, default 2.0)
 * b:   cursore B da 0 a 1 (0 = nessuna sfocatura extra; 1 = B_MAX_FRAC del lato lungo, con risposta più dolce all'inizio)
 *
 * Tutte le dimensioni "in pixel" sono ricondotte a frazioni del lato lungo (LAVORO = 1000, LOW = 504,
 * pari ai valori che nel codice Python valevano per una foto da 2016 px), quindi anteprima e finale si somigliano.
 */

private const val LAVORO = 1000.0       // lato lungo di lavoro per mappa di sfocatura e alpha
private const val LOW = 504.0           // lato lungo delle mappe a bassa risoluzione (in Python: k=0.25 su 2016 px)
private const val B_MAX_FRAC = 0.06     // B=1 -> sfocatura gaussiana aggiuntiva del 6% del lato lungo (121 px su 2016 px)

// Stima del fuoco per confronto tra le due foto (vedi stimaFuocoRel)
private const val USA_DUE_FOTO = true   // true = fuoco stimato confrontando le due foto; false = metodo originale a foto singola
private const val PROPAGAZIONE_MULTI = true   // true = se una zona liscia non ha evidenza, ereditala da zone più lontane (raggio 6%); false = come l'originale
private const val S0 = 3.0              // valore di s dello sfondo. Più basso = più area a fuoco a parità di tau
private const val PERC_BG = 0.25        // percentile dello score usato come "livello tipico dello sfondo"
private val BANDE = listOf(Pair(1.0, 2.0))   // coppie di sigma (px a risoluzione LAVORO) delle bande DoG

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

private fun percentileAll(m: Mat, p: Double): Double {
    val n = m.total().toInt()
    val a = FloatArray(n); m.get(0, 0, a); a.sort()
    return a[((n - 1) * p).toInt()].toDouble()
}

private fun percentileMasked(m: Mat, mask: Mat, p: Double): Double {
    val n = m.total().toInt()
    val a = FloatArray(n); m.get(0, 0, a)
    val mk = ByteArray(n); mask.get(0, 0, mk)
    val l = FloatArray(n); var c = 0
    for (i in 0 until n) if (mk[i].toInt() != 0) l[c++] = a[i]
    if (c == 0) return 0.0
    java.util.Arrays.sort(l, 0, c)
    return l[((c - 1) * p).toInt()].toDouble()
}

/** Energia locale di una banda passa-banda (differenza di gaussiane s1/s2), mediata su una finestra win x win. */
private fun bandEnergy(img: Mat, s1: Double, s2: Double, win: Int, out: Mat) {
    scoped {
        val a = mat(); blur(img, a, s1)
        val b = mat(); blur(img, b, s2)
        val d = mat(); Core.subtract(a, b, d)
        val d2 = mat(); Core.multiply(d, d, d2)
        Imgproc.boxFilter(d2, out, -1, Size(win.toDouble(), win.toDouble()), Point(-1.0, -1.0), true, Core.BORDER_REFLECT)
    }
}

/**
 * Alternativa a stimaBlur che sfrutta entrambe le foto (già registrate). Invece di chiedersi "quanto è sfocata
 * questa zona?" (ambiguo: una zona frastagliata sfocata e una piatta nitida possono sembrare uguali), si chiede
 * "quanto è PIÙ nitida la foto a fuoco rispetto a quella di sfondo, nello stesso punto?". Il dettaglio originale
 * della scena è identico nelle due foto e si semplifica nel rapporto, resta solo l'effetto della messa a fuoco.
 *
 * Stessa interfaccia di stimaBlur: (gray32 a scala sc, s, evidenza). s è piccolo dove F è molto più nitida di B,
 * vale ~S0 dove la nitidezza è uguale (sfondo), quindi alphaWork/tau continuano a funzionare senza modifiche:
 * alpha = 0.5 quando il rapporto di nitidezza è tau volte quello tipico dello sfondo (a meno di S0/tau).
 */
private fun stimaFuocoRel(fw: Mat, bg: Mat, sc: Double): Triple<Mat, Mat, Mat> {
    val g = Mat(); val sig = Mat(); val den = Mat()
    scoped {
        fun gray32(bgr: Mat, dst: Mat) {
            val gr = mat(); Imgproc.cvtColor(bgr, gr, Imgproc.COLOR_BGR2GRAY)
            val gs = mat(); Imgproc.resize(gr, gs, Size(), sc, sc, Imgproc.INTER_AREA)
            gs.convertTo(dst, CvType.CV_32F)
        }
        // contrasto relativo (grigio / luminosità locale): annulla le differenze di esposizione tra i due scatti
        fun norm(src: Mat): Mat {
            val loc = mat(); blur(src, loc, 0.03 * LAVORO); Core.add(loc, Scalar(8.0), loc)
            val r = mat(); Core.divide(src, loc, r, 100.0)
            return r
        }
        gray32(fw, g)
        val gB = mat(); gray32(bg, gB)
        val f = norm(g); val b = norm(gB)
        val num = track(Mat.zeros(g.size(), CvType.CV_32F))
        val wsum = track(Mat.zeros(g.size(), CvType.CV_32F))
        val tf = mat(); val tb = mat()
        for ((s1, s2) in BANDE) {
            bandEnergy(f, s1, s2, (3 * s2).toInt() or 1, tf)
            bandEnergy(b, s1, s2, (3 * s2).toInt() or 1, tb)
            scoped {
                val mn = mat(); Core.min(tf, tb, mn)
                val nf = percentileAll(mn, 0.10)                      // pavimento di rumore della banda
                val eps = 4 * nf + 1e-6
                val a1 = mat(); Core.add(tf, Scalar(eps), a1)
                val a2 = mat(); Core.add(tb, Scalar(eps), a2)
                val q = mat(); Core.divide(a1, a2, q)
                val lr = mat(); Core.log(q, lr)                       // log del rapporto di nitidezza F/B
                val mx = mat(); Core.max(tf, tb, mx)
                Core.subtract(mx, Scalar(4 * nf), mx); Core.max(mx, Scalar(0.0), mx)   // peso = evidenza sopra il rumore
                val t = mat(); Core.multiply(lr, mx, t)
                Core.add(num, t, num); Core.add(wsum, mx, wsum)
            }
        }
        val wd = mat(); Core.max(wsum, Scalar(1e-9), wd)
        val score = mat(); Core.divide(num, wd, score)
        // livello tipico dello sfondo: percentile basso dello score dove c'è evidenza (si assume che lo sfondo
        // occupi almeno ~25% delle zone con dettaglio)
        val ok = mat(); Core.compare(wsum, Scalar(percentilePos(wsum, 0.35)), ok, Core.CMP_GE)
        val ref = minOf(percentileMasked(score, ok, PERC_BG), 0.3)
        val e = mat(); score.convertTo(e, CvType.CV_32F, -1.0, ref)
        Core.exp(e, e)
        e.convertTo(sig, CvType.CV_32F, S0, 0.0)
        Core.min(sig, Scalar(40.0), sig)
        wsum.copyTo(den)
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
private fun computeSMap(fw: Mat, bg: Mat): Mat {
    val sc = LAVORO / max(fw.rows(), fw.cols()).toDouble()
    val (g, sig0, den) = if (USA_DUE_FOTO) stimaFuocoRel(fw, bg, sc) else stimaBlur(fw, sc, 8.0)
    val s = Mat()
    scoped {
        val thr = percentilePos(den, 0.35)
        val af = mat(); Core.compare(den, Scalar(thr), af, Core.CMP_GE)
        val wgt = mat(); af.convertTo(wgt, CvType.CV_32F, 1.0 / 255.0, 0.0)
        val g01 = mat(); g.convertTo(g01, CvType.CV_32F, 1.0 / 255.0, 0.0)
        val sw = mat(); Core.multiply(sig0, wgt, sw)
        // propagazione lungo l'immagine guida a raggi crescenti: le zone piatte senza evidenza propria ereditano
        // il valore dalle zone con dettaglio più vicine (prima raggio 3%, poi 6% del lato lungo)
        s.create(g.rows(), g.cols(), CvType.CV_32F); s.setTo(Scalar(99.0))
        val done = track(Mat.zeros(g.size(), CvType.CV_8U))
        val raggi = if (PROPAGAZIONE_MULTI) doubleArrayOf(0.03, 0.06) else doubleArrayOf(0.03)
        for ((i, rf) in raggi.withIndex()) {
            scoped {
                val r = max(4, (rf * max(g.rows(), g.cols())).toInt())
                val eps = 2e-3 * (1 shl i)
                val num = mat(); guided(g01, sw, r, eps, num)
                val d2 = mat(); guided(g01, wgt, r, eps, d2)
                val ev = mat(); Core.compare(d2, Scalar(0.2), ev, Core.CMP_GT)
                val nd = mat(); Core.bitwise_not(done, nd)
                val use = mat(); Core.bitwise_and(ev, nd, use)
                val dm = mat(); Core.max(d2, Scalar(0.2), dm)
                val q = mat(); Core.divide(num, dm, q)
                q.copyTo(s, use)
                Core.bitwise_or(done, use, done)
            }
        }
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
private fun alphaWork(s: Mat, tau: Double): Mat {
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
        blur(ag, out, 1.0); clip(out, 0.0, 1.0)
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
private class Frame(val aS: Mat) {
    val ringS = Mat()
    val bS = ArrayList<Mat>()          // sfondo sintetico a bassa risoluzione (canali B,G,R)
    val fondoBlur = ArrayList<Mat>()   // sfondo completo con sfocatura extra (solo se B > 0)
    fun release() {
        aS.release(); ringS.release()
        for (m in bS) m.release(); for (m in fondoBlur) m.release()
        bS.clear(); fondoBlur.clear()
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

    fun build(aw: Mat, bFrac: Double): Frame {
        val aS = Mat(); sampleBand(aw, ws, hs, 0, 0, ws, hs, aS)
        val fr = Frame(aS)
        scoped {
            val wbg = mat(); aS.convertTo(wbg, CvType.CV_32F, -1.0, 1.0)
            val bw0 = mat(); blur(wbg, bw0, sbS)
            val den = mat(); Core.max(bw0, Scalar(1e-3), den)
            val bl = mat(); blur(aS, bl, 2.5 * sbS)
            bl.convertTo(fr.ringS, CvType.CV_32F, 2.0, 0.0); clip(fr.ringS, 0.0, 1.0)
            val z = mat(); Core.compare(aS, Scalar(0.02), z, Core.CMP_LT)
            val zc = Core.countNonZero(z)
            val invRing = mat(); fr.ringS.convertTo(invRing, CvType.CV_32F, -1.0, 1.0)
            val sg = bFrac * LOW
            var denB: Mat? = null
            if (bFrac > 0) { val x = mat(); blur(wbg, x, sg); denB = mat(); Core.max(x, Scalar(1e-3), denB) }
            for (c in 0..2) {
                val fc = mat(); Core.multiply(fsLow[c], gains[c], fc); clip(fc, 0.0, 255.0)
                val fw = mat(); Core.multiply(fc, wbg, fw)
                val fb = mat(); blur(fw, fb, sbS)
                val bs = Mat(); Core.divide(fb, den, bs)                // sfondo sintetico (solo pixel di sfondo)
                if (zc > 6) {                                           // allineo l'esposizione di B allo sfondo reale
                    val m1 = medianMasked(ssLow[c], z); val m2 = medianMasked(bs, z)
                    bs.convertTo(bs, CvType.CV_32F, m1 / max(m2, 1e-3), 0.0)
                }
                fr.bS.add(bs)
                if (denB != null) {
                    val t1 = mat(); Core.multiply(ssLow[c], invRing, t1)
                    val t2 = mat(); Core.multiply(bs, fr.ringS, t2)
                    val fondo = mat(); Core.add(t1, t2, fondo)
                    val f2 = mat(); Core.multiply(fondo, wbg, f2)       // sfocatura extra normalizzata sul solo sfondo
                    val f3 = mat(); blur(f2, f3, sg)
                    val out = Mat(); Core.divide(f3, denB, out); fr.fondoBlur.add(out)
                }
            }
        }
        return fr
    }

    fun renderBand(fr: Frame, aw: Mat, bFrac: Double, x0: Int, y0: Int, bandW: Int, bandH: Int, out: Mat) {
        scoped {
            val alpha = mat(); sampleBand(aw, W, H, x0, y0, bandW, bandH, alpha)
            val invA = mat(); alpha.convertTo(invA, CvType.CV_32F, -1.0, 1.0)
            val fb = mat(); warpBand(fuoco, wm, 1.0, x0, y0, bandW, bandH, fb, Imgproc.INTER_LANCZOS4)
            val bgb = track(bg.submat(y0, y0 + bandH, x0, x0 + bandW))
            val fch = ArrayList<Mat>(); Core.split(fb, fch); fch.forEach { track(it) }
            val bch = ArrayList<Mat>(); Core.split(bgb, bch); bch.forEach { track(it) }
            var ringB: Mat? = null; var invRingB: Mat? = null
            if (bFrac <= 0) {
                ringB = mat(); sampleBand(fr.ringS, W, H, x0, y0, bandW, bandH, ringB)
                invRingB = mat(); ringB.convertTo(invRingB, CvType.CV_32F, -1.0, 1.0)
            }
            val outCh = ArrayList<Mat>()
            for (c in 0..2) {
                val g = mat(); sampleBand(gains[c], W, H, x0, y0, bandW, bandH, g)
                val f32 = mat(); fch[c].convertTo(f32, CvType.CV_32F)
                val fcorr = mat(); Core.multiply(f32, g, fcorr); clip(fcorr, 0.0, 255.0)
                val fondo = mat()
                if (bFrac > 0) {
                    sampleBand(fr.fondoBlur[c], W, H, x0, y0, bandW, bandH, fondo)
                } else {
                    val bsB = mat(); sampleBand(fr.bS[c], W, H, x0, y0, bandW, bandH, bsB)
                    val b32 = mat(); bch[c].convertTo(b32, CvType.CV_32F)
                    val t1 = mat(); Core.multiply(b32, invRingB!!, t1)
                    val t2 = mat(); Core.multiply(bsB, ringB!!, t2)
                    Core.add(t1, t2, fondo)
                }
                val p1 = mat(); Core.multiply(fcorr, alpha, p1)
                val p2 = mat(); Core.multiply(fondo, invA, p2)
                val res = mat(); Core.add(p1, p2, res)
                val o8 = track(Mat()); res.convertTo(o8, CvType.CV_8U); outCh.add(o8)
            }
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

    /** Sfocatura gaussiana aggiuntiva (frazione del lato lungo) per la posizione b del cursore.
     *  Ampiezza FISSA, indipendente da quanto la seconda foto risulti sfocata: così il cursore ha sempre un effetto visibile. */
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
            val s = computeSMap(fw, b)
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

    /** Anteprima a ~1000 px. Il Bitmap è nell'orientamento del sensore: l'Activity lo ruota come già fa per la miniatura. */
    fun preview(tau: Double, bCursor: Double): Bitmap? {
        val c = comp ?: return null
        val s = sMap ?: return null
        val aw = alphaWork(s, tau)
        val bf = extraFrac(bCursor)
        var fr: Frame? = null
        val out = Mat(c.H, c.W, CvType.CV_8UC3)
        val rgba = Mat()
        try {
            fr = c.build(aw, bf)
            c.renderBand(fr, aw, bf, 0, 0, c.W, c.H, out)
            Imgproc.cvtColor(out, rgba, Imgproc.COLOR_BGR2RGBA)
            val bmp = Bitmap.createBitmap(c.W, c.H, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(rgba, bmp)
            return bmp
        } finally {
            fr?.release(); aw.release(); out.release(); rgba.release()
        }
    }

    /** Elaborazione finale a piena risoluzione, a bande. Ritorna i byte del JPEG (EXIF della foto a fuoco copiato) o null. */
    fun renderFinal(tau: Double, bCursor: Double): ByteArray? {
        val s = sMap ?: return null
        val p = pb ?: return null
        var f: Mat? = null; var g: Mat? = null; var c: Composer? = null
        var aw: Mat? = null; var fr: Frame? = null; var out: Mat? = null
        try {
            f = decode(focusJpeg, 1); g = decode(bgJpeg, 1)
            if (f.empty() || g.empty()) { failReason = "memoria insufficiente"; return null }
            val rx = f.cols().toDouble() / p.cols(); val ry = f.rows().toDouble() / p.rows()
            val wF = doubleArrayOf(wPrev[0], wPrev[1], wPrev[2] * rx, wPrev[3], wPrev[4], wPrev[5] * ry)
            c = Composer(f, g, wF, sbFrac)
            aw = alphaWork(s, tau)
            val bf = extraFrac(bCursor)
            fr = c.build(aw, bf)
            out = Mat(c.H, c.W, CvType.CV_8UC3)
            val bandH = max(16, 1_500_000 / c.W)
            var y = 0
            while (y < c.H) {
                val bh = minOf(bandH, c.H - y)
                c.renderBand(fr, aw, bf, 0, y, c.W, bh, out)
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
            fr?.release(); aw?.release(); out?.release(); c?.release(); f?.release(); g?.release()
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
