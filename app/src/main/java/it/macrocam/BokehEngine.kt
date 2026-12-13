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
 * Ritocchi (strokes): gomme [±raggio, u0, v0, ...] e pennello LIVELLO [BK_LEVEL_TAG + livello, raggio, u0, v0, ...].
 * Il livello (0 = nitido, 1 = sfondo attuale) vale solo dove la maschera sostituisce la foto a fuoco.
 *
 * tau: tolleranza T (valore reale, consigliato 0.5..3.5, default 2.0)
 * b:   cursore B da 0 a 1 (0 = nessuna sfocatura extra; 1 = B_MAX_FRAC del lato lungo, con risposta più dolce all'inizio)
 *
 * Tutte le dimensioni "in pixel" sono ricondotte a frazioni del lato lungo (LAVORO = 1000, LOW = 504,
 * pari ai valori che nel codice Python valevano per una foto da 2016 px), quindi anteprima e finale si somigliano.
 */

private const val LAVORO = 1000.0       // lato lungo di lavoro per mappa di sfocatura e alpha
private const val LOW = 504.0           // lato lungo delle mappe a bassa risoluzione (in Python: k=0.25 su 2016 px)
private const val TINT = 0.7            // intensità massima della tinta rossa (anteprima) sulle zone sostituite dallo sfondo
private const val EDGE_MAX = 14.0       // M=1 -> sfocatura del bordo della maschera: sigma 1 + 14 px a risoluzione LAVORO (~1.4% del lato lungo)
private const val B_MAX_FRAC = 0.06     // B=1 -> sfocatura gaussiana aggiuntiva del 6% del lato lungo (121 px su 2016 px)

const val BK_LEVEL_TAG = 10f         // primo elemento di un tratto LIVELLO = BK_LEVEL_TAG + livello (0..1)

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
private class Frame(val aS: Mat) {
    val ringS = Mat()
    val bS = ArrayList<Mat>()          // sfondo sintetico a bassa risoluzione (canali B,G,R)
    val fondoBlur = ArrayList<Mat>()   // sfondo completo con sfocatura extra (solo se B > 0)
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

    fun build(aw: Mat, bFrac: Double, levels: Boolean = false): Frame {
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
            if (levels) {
                // Livelli intermedi: foto a fuoco sfocata in digitale, senza il soggetto (convoluzione pesata su 1 - alpha).
                // Progressione quadratica: passi fini vicino al nitido, dove la dissolvenza tra due livelli si nota di più.
                val total = sqrt(sbS * sbS + (bFrac * LOW) * (bFrac * LOW))
                for (lv in 1..3) {
                    val s = max(0.6, total * lv * lv / 16.0)
                    val d = mat(); blur(wbg, d, s); val dm = mat(); Core.max(d, Scalar(1e-3), dm)
                    for (c in 0..2) {
                        val fc = mat(); Core.multiply(fsLow[c], gains[c], fc); clip(fc, 0.0, 255.0)
                        val fw = mat(); Core.multiply(fc, wbg, fw)
                        val fb = mat(); blur(fw, fb, s)
                        val out = Mat(); Core.divide(fb, dm, out); fr.mid.add(out)
                    }
                }
            }
        }
        return fr
    }

    /** La foto a fuoco allineata al fondo, alla stessa dimensione dell'anteprima (serve solo alla tinta rossa). */
    fun warpFocus(dst: Mat) { warpBand(fuoco, wm, 1.0, 0, 0, W, H, dst, Imgproc.INTER_LINEAR) }

    fun renderBand(fr: Frame, aw: Mat, bFrac: Double, x0: Int, y0: Int, bandW: Int, bandH: Int, out: Mat, lw: Mat? = null) {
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
            // pesi dei 5 gradini (0, 1/4, 1/2, 3/4, 1): interpolazione lineare tra i due più vicini al livello del pixel
            var pesi: Array<Mat>? = null
            if (lw != null) {
                val lv = mat(); sampleBand(lw, W, H, x0, y0, bandW, bandH, lv)
                pesi = Array(5) { n ->
                    val d = mat(); Core.absdiff(lv, Scalar(n / 4.0), d)
                    val w = mat(); d.convertTo(w, CvType.CV_32F, -4.0, 1.0); clip(w, 0.0, 1.0)
                    w
                }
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
                val p = pesi
                if (p != null) {
                    val mix = mat(); Core.multiply(fcorr, p[0], mix)          // gradino 0 = foto a fuoco
                    for (n in 1..3) {
                        val m = mat(); sampleBand(fr.mid[(n - 1) * 3 + c], W, H, x0, y0, bandW, bandH, m)
                        val t = mat(); Core.multiply(m, p[n], t); Core.add(mix, t, mix)
                    }
                    val t = mat(); Core.multiply(fondo, p[4], t); Core.add(mix, t, fondo)   // gradino 4 = sfondo attuale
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
    /** Cursore M (0..1) -> sigma di sfumatura del bordo. Quadratico: più fine vicino a 0, dove 0 = comportamento originale. */
    private fun edgeSigma(v: Double): Double = 1.0 + EDGE_MAX * v * v

    /**
     * Maschera finale = maschera automatica (dipende da T e M) + ritocchi a mano applicati nell'ordine in cui sono stati fatti.
     * Ogni tratto è [raggio, u0, v0, u1, v1, ...] con coordinate normalizzate 0..1 nell'orientamento del sensore e raggio
     * come frazione del lato lungo; raggio NEGATIVO = gomma "più" (aggiunge maschera), positivo = gomma "meno" (cancella).
     * Ogni tratto viene calcolato solo sul proprio rettangolo, così il costo resta basso anche con molti tratti. I ritocchi
     * restano validi quando si muove T. Non c'è stato condiviso tra thread: tutto si ridisegna a ogni chiamata.
     */
    private fun makeAlpha(s: Mat, tau: Double, edgeCursor: Double, strokes: List<FloatArray>?): Mat {
        val edge = edgeSigma(edgeCursor)
        val aw = alphaWork(s, tau, edge)
        if (strokes.isNullOrEmpty()) return aw
        val sg = max(2.0, edge)                                   // bordo del pennello: almeno 2 px, poi segue il cursore M
        for (st in strokes) {
            if (st.size < 3 || st[0] >= BK_LEVEL_TAG) continue        // i tratti LIVELLO non toccano la maschera
            stamp(aw, st, 1, abs(st[0]), sg, if (st[0] < 0f) 1.0 else 0.0)
        }
        clip(aw, 0.0, 1.0)
        return aw
    }

    /** Mappa del livello di sfocatura (1 ovunque, poi i tratti LIVELLO in ordine). null se non ce ne sono. */
    private fun makeLevel(rows: Int, cols: Int, edgeCursor: Double, strokes: List<FloatArray>?): Mat? {
        if (strokes == null || strokes.none { it[0] >= BK_LEVEL_TAG }) return null
        val lw = Mat(rows, cols, CvType.CV_32F, Scalar(1.0))
        val sg = max(2.0, edgeSigma(edgeCursor))
        for (st in strokes) {
            if (st.size < 4 || st[0] < BK_LEVEL_TAG) continue
            stamp(lw, st, 2, st[1], sg, (st[0] - BK_LEVEL_TAG).toDouble().coerceIn(0.0, 1.0))
        }
        return lw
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

    /**
     * Vista "rosso": al posto dell'anteprima mostra la foto a fuoco, tinta di rosso (fino a TINT) in proporzione a quanto
     * ogni zona è fuori maschera, cioè sostituita dallo sfondo. Così si vede cosa c'è sotto la sfocatura.
     */
    private fun drawTint(out: Mat, aw: Mat, c: Composer, lw: Mat?) {
        scoped {
            val red = mat(); aw.convertTo(red, CvType.CV_32F, -1.0, 1.0)      // 1 - alpha
            if (lw != null) Core.multiply(red, lw, red)                       // il tono del rosso segue il livello
            val big = mat(); Imgproc.resize(red, big, Size(out.cols().toDouble(), out.rows().toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            val w8 = mat(); big.convertTo(w8, CvType.CV_8U, 255.0 * TINT, 0.0)                // TINT * (1 - alpha) * livello, scalato a 0..255
            val fo = mat(); c.warpFocus(fo)                                                   // foto a fuoco, 8 bit BGR, stessa dimensione di out
            val n = out.total().toInt()
            val px = ByteArray(n * 3); fo.get(0, 0, px)
            val wt = ByteArray(n); w8.get(0, 0, wt)
            for (i in 0 until n) {
                val t = wt[i].toInt() and 255
                if (t == 0) continue
                val k = 255 - t; val j = i * 3                                                // pixel BGR
                px[j] = (((px[j].toInt() and 255) * k) / 255).toByte()
                px[j + 1] = (((px[j + 1].toInt() and 255) * k) / 255).toByte()
                px[j + 2] = (((px[j + 2].toInt() and 255) * k + 255 * t) / 255).toByte()
            }
            out.put(0, 0, px)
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

    /** Anteprima a ~1000 px. Il Bitmap è nell'orientamento del sensore: l'Activity lo ruota come già fa per la miniatura. */
    fun preview(tau: Double, bCursor: Double, edgeCursor: Double = 0.0, strokes: List<FloatArray>? = null, tint: Boolean = false): Bitmap? {
        val c = comp ?: return null
        val s = sMap ?: return null
        val aw = makeAlpha(s, tau, edgeCursor, strokes)
        val bf = extraFrac(bCursor)
        val lw = makeLevel(aw.rows(), aw.cols(), edgeCursor, strokes)
        var fr: Frame? = null
        val out = Mat(c.H, c.W, CvType.CV_8UC3)
        val rgba = Mat()
        try {
            fr = c.build(aw, bf, lw != null)
            c.renderBand(fr, aw, bf, 0, 0, c.W, c.H, out, lw)
            if (tint) drawTint(out, aw, c, lw)                    // la vista rossa è solo nell'anteprima, mai nella foto finale
            Imgproc.cvtColor(out, rgba, Imgproc.COLOR_BGR2RGBA)
            val bmp = Bitmap.createBitmap(c.W, c.H, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(rgba, bmp)
            return bmp
        } finally {
            fr?.release(); aw.release(); lw?.release(); out.release(); rgba.release()
        }
    }

    /** Elaborazione finale a piena risoluzione, a bande. Ritorna i byte del JPEG (EXIF della foto a fuoco copiato) o null. */
    fun renderFinal(tau: Double, bCursor: Double, edgeCursor: Double = 0.0, strokes: List<FloatArray>? = null): ByteArray? {
        val s = sMap ?: return null
        val p = pb ?: return null
        var f: Mat? = null; var g: Mat? = null; var c: Composer? = null
        var aw: Mat? = null; var lw: Mat? = null; var fr: Frame? = null; var out: Mat? = null
        try {
            f = decode(focusJpeg, 1); g = decode(bgJpeg, 1)
            if (f.empty() || g.empty()) { failReason = "memoria insufficiente"; return null }
            val rx = f.cols().toDouble() / p.cols(); val ry = f.rows().toDouble() / p.rows()
            val wF = doubleArrayOf(wPrev[0], wPrev[1], wPrev[2] * rx, wPrev[3], wPrev[4], wPrev[5] * ry)
            c = Composer(f, g, wF, sbFrac)
            aw = makeAlpha(s, tau, edgeCursor, strokes)
            lw = makeLevel(aw.rows(), aw.cols(), edgeCursor, strokes)
            val bf = extraFrac(bCursor)
            fr = c.build(aw, bf, lw != null)
            out = Mat(c.H, c.W, CvType.CV_8UC3)
            val bandH = max(16, 1_500_000 / c.W)
            var y = 0
            while (y < c.H) {
                val bh = minOf(bandH, c.H - y)
                c.renderBand(fr, aw, bf, 0, y, c.W, bh, out, lw)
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
            fr?.release(); aw?.release(); lw?.release(); out?.release(); c?.release(); f?.release(); g?.release()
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
