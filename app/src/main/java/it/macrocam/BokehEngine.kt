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

    fun build(m1: Mat, bFrac: Double, fraz: DoubleArray): Frame {
        val fr = Frame(Mat())
        scoped {
            val wbg0 = mat(); sampleBand(m1, ws, hs, 0, 0, ws, hs, wbg0)
            // sorgente della sfocatura: solo lo sfondo, senza la fascia di bordo (dove il colore del soggetto sbava)
            val wbg = mat(); Imgproc.erode(wbg0, wbg, track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(5.0, 5.0))))
            for (lv in 0..4) {
                val sg = max(1.8, fraz[lv] * bFrac * LOW)      // almeno 1,8 px: deve riempire la fascia esclusa
                val d = mat(); blur(wbg, d, sg); val den = mat(); Core.add(d, Scalar(0.02), den)
                for (c in 0..2) {
                    val fw = mat(); Core.multiply(fsLow[c], wbg, fw, 1.0, CvType.CV_32F)
                    val fb = mat(); blur(fw, fb, sg)
                    val fs = mat(); Core.addWeighted(fb, 1.0, fsLow[c], 0.02, 0.0, fs)   // 2% della foto: niente buchi scuri dove mancano sorgenti
                    val out = Mat(); Core.divide(fs, den, out); fr.mid.add(out)
                }
            }
        }
        return fr
    }

    /** La foto a fuoco allineata al fondo, alla stessa dimensione dell'anteprima (serve solo alla tinta rossa). */
    fun warpFocus(dst: Mat) { warpBand(fuoco, wm, 1.0, 0, 0, W, H, dst, Imgproc.INTER_LINEAR) }

    fun renderBand(fr: Frame, m: List<Mat>, x0: Int, y0: Int, bandW: Int, bandH: Int, out: Mat) {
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
            val outCh = ArrayList<Mat>()
            for (c in 0..2) {
                val f32 = mat(); fch[c].convertTo(f32, CvType.CV_32F)
                val acc = mat(); Core.multiply(f32, w[0], acc)
                for (n in 1..5) {
                    val b = mat(); sampleBand(fr.mid[(n - 1) * 3 + c], W, H, x0, y0, bandW, bandH, b)
                    val t = mat(); Core.multiply(b, w[n], t); Core.add(acc, t, acc)
                }
                val o8 = track(Mat()); acc.convertTo(o8, CvType.CV_8U); outCh.add(o8)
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

    /** Le 5 maschere annidate: la 1 è lo sfondo stimato (T, M), le altre nascono vuote; poi si rigiocano i ritocchi. */
    private fun makeLevels(s: Mat, tau: Double, edgeCursor: Double, strokes: List<FloatArray>?): List<Mat> {
        val edge = edgeSigma(edgeCursor)
        val aw = alphaWork(s, tau, edge)
        val m1 = Mat(); aw.convertTo(m1, CvType.CV_32F, -1.0, 1.0); aw.release(); clip(m1, 0.0, 1.0)
        val m = listOf(m1) + List(4) { Mat.zeros(m1.rows(), m1.cols(), CvType.CV_32F) }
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
    fun preview(tau: Double, bCursor: Double, edgeCursor: Double = 0.0, strokes: List<FloatArray>? = null, spread: Boolean = false): Bitmap? {
        val c = comp ?: return null
        val s = sMap ?: return null
        val m = makeLevels(s, tau, edgeCursor, strokes)
        var fr: Frame? = null
        val out = Mat(c.H, c.W, CvType.CV_8UC3)
        val rgba = Mat()
        try {
            fr = c.build(m[0], extraFrac(bCursor), frazioni(m, spread))
            c.renderBand(fr, m, 0, 0, c.W, c.H, out)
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
                    spread: Boolean = false): ByteArray? {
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
            fr = c.build(lv[0], extraFrac(bCursor), frazioni(lv, spread))
            out = Mat(c.H, c.W, CvType.CV_8UC3)
            val bandH = max(16, 1_500_000 / c.W)
            var y = 0
            while (y < c.H) {
                val bh = minOf(bandH, c.H - y)
                c.renderBand(fr, lv, 0, y, c.W, bh, out)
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
