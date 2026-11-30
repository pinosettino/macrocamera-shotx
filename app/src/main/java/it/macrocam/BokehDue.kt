package it.macrocam

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import java.io.ByteArrayOutputStream
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Bokeh da DUE foto: nitida + fuoco al minimo (sfondo sfocato dall'ottica, quindi bokeh vero).
 * Porting di registra.py / mappa_fuoco.py / composizione.py.
 *
 *  1. la foto nitida viene ingrandita/allineata sulla sfocata (ECC affine, un solo ricampionamento);
 *  2. si misura la sfocatura locale della foto nitida e la si propaga lungo i bordi (filtro guidato);
 *  3. dalla tolleranza [tau] si ricava un'opacità graduale (1 = nitido, 0 = sfocato);
 *  4. attorno ai soggetti lo sfondo reale è sostituito da uno sfondo sintetico (nitida sfocata, solo pixel di sfondo),
 *     con correzione tonale a bassa frequenza verso lo sfondo reale; poi composizione e ritaglio.
 *
 * Va chiamato fuori dal thread dell'interfaccia, dopo OpenCVLoader.initLocal().
 */
object BokehDue {
    /** Tolleranza sulla sfocatura: più alta = più cose restano nitide. 1.4 è il valore di partenza (macro, soggetto singolo). */
    @Volatile var tau = 1.4

    private const val LAVORO = 1000                      // lato lungo per misurare la nitidezza
    private const val SOGLIA_BORDO = 12.0                // gradiente minimo (su 255) perché un bordo conti: sotto è rumore
    private val LATI = intArrayOf(2400, 1600, 1200)      // lato lungo di lavoro; se manca memoria si riprova più piccolo
    private val F32 = CvType.CV_32F
    private val ZERO = Size(0.0, 0.0)
    private val ANCHOR = Point(-1.0, -1.0)

    /** jpegs[0] = foto nitida, jpegs[1] = foto al minimo del fuoco. Restituisce il JPEG già raddrizzato. */
    fun process(jpegs: List<ByteArray>, ori: Int): ByteArray {
        require(jpegs.size >= 2) { "servono 2 foto" }
        Core.setNumThreads(2)
        var last: Throwable? = null
        for (side in LATI) {
            try {
                return run(jpegs[0], jpegs[1], ori, side)
            } catch (e: Throwable) {       // anche OutOfMemoryError: si riprova a risoluzione minore
                last = e
                System.gc()
            }
        }
        throw RuntimeException(last?.message ?: "elaborazione non riuscita", last)
    }

    private fun run(sharpJ: ByteArray, blurJ: ByteArray, ori: Int, side: Int): ByteArray {
        val a0 = decode(sharpJ, side)
        val b = fit(decode(blurJ, side), a0)
        // la nitida (più piccola) viene portata sul riferimento della sfocata (più grande): niente bordi vuoti
        val al = align(b, a0, null, 6.0, null)
        if (al.img !== a0) a0.release()
        val a = al.img
        val valid = al.valid
        val alpha = alphaFuoco(a, valid)
        val out = componi(a, b, alpha)
        val bytes = encode(out, valid, ori)
        for (m in listOf(alpha, a, b, valid, out)) m.release()
        return bytes
    }

    // ------------------------------------------------------------------
    // Opacità della foto nitida
    // ------------------------------------------------------------------
    internal fun grad(g: Mat, s: Double): Mat {
        val q = Mat()
        Imgproc.GaussianBlur(g, q, ZERO, s)
        val gx = Mat()
        val gy = Mat()
        Imgproc.Sobel(q, gx, F32, 1, 0)
        Imgproc.Sobel(q, gy, F32, 0, 1)
        val m = Mat()
        Core.magnitude(gx, gy, m)
        q.release(); gx.release(); gy.release()
        return m
    }

    /** Percentile (0..100) dei soli valori > 0, su un campione; la Mat deve essere a un canale float e continua. */
    internal fun pctPos(m: Mat, p: Double): Double {
        val n = m.total().toInt()
        val all = FloatArray(n)
        m.get(0, 0, all)
        val step = max(1, n / 200_000)
        val v = ArrayList<Float>()
        var i = 0
        while (i < n) { if (all[i] > 0f) v.add(all[i]); i += step }
        if (v.isEmpty()) return 0.0
        v.sort()
        return v[((p / 100.0) * (v.size - 1)).roundToInt().coerceIn(0, v.size - 1)].toDouble()
    }

    /** Tiene solo le componenti connesse con area >= minArea (8U 0/255 -> 8U 0/255). */
    internal fun removeSmall(bin8: Mat, minArea: Int): Mat {
        val labels = Mat()
        val stats = Mat()
        val cent = Mat()
        val n = Imgproc.connectedComponentsWithStats(bin8, labels, stats, cent, 8, CvType.CV_32S)
        val st = IntArray(n * 5)
        stats.get(0, 0, st)
        val keep = BooleanArray(n) { it > 0 && st[it * 5 + 4] >= minArea }
        val lab = IntArray(bin8.rows() * bin8.cols())
        labels.get(0, 0, lab)
        val bytes = ByteArray(lab.size) { if (keep[lab[it]]) (-1).toByte() else 0 }
        val out = Mat(bin8.rows(), bin8.cols(), CvType.CV_8U)
        out.put(0, 0, bytes)
        labels.release(); stats.release(); cent.release()
        return out
    }

    /** 1 = nitido, 0 = sfocato; stessa dimensione di 'a'. 'valid' azzera i bordi vuoti dell'allineamento. */
    private fun alphaFuoco(a: Mat, valid: Mat): Mat {
        val h = a.rows()
        val w = a.cols()
        val sc = min(LAVORO.toDouble() / max(w, h), 1.0)
        val g0 = gray(a)
        val g = Mat()
        Imgproc.resize(g0, g, ZERO, sc, sc, Imgproc.INTER_AREA)
        g0.release()

        // sfocatura del bordo dal rapporto dei gradienti a due livelli (sa = 1, sb = 2)
        val ma = grad(g, 1.0)
        val mb = grad(g, 2.0)
        val dil = Mat()
        Imgproc.dilate(ma, dil, Mat.ones(5, 5, CvType.CV_8U))
        val p1 = Mat()
        Core.compare(ma, dil, p1, Core.CMP_GE)
        val p2 = Mat()
        Core.compare(ma, Scalar(SOGLIA_BORDO / 255.0), p2, Core.CMP_GT)
        Core.bitwise_and(p1, p2, p1)
        val pf = Mat()
        p1.convertTo(pf, F32, 1.0 / 255.0)
        val mbc = Mat()
        Core.max(mb, Scalar(1e-3 / 255.0), mbc)
        val r = Mat()
        Core.divide(ma, mbc, r)
        Core.multiply(r, pf, r)
        Core.max(r, Scalar(1.0005), r)
        Core.min(r, Scalar(2.0), r)
        val r2 = Mat()
        Core.multiply(r, r, r2)
        val num = Mat()
        r2.convertTo(num, F32, -1.0, 4.0)
        Core.max(num, Scalar(0.0), num)
        val den = Mat()
        Core.subtract(r2, Scalar(1.0), den)
        val sig = Mat()
        Core.divide(num, den, sig)
        Core.sqrt(sig, sig)

        // media pesata (peso = forza dei bordi) su un raggio di 8 px
        val wgt = Mat()
        Core.multiply(pf, ma, wgt)
        val sw = Mat()
        Core.multiply(sig, wgt, sw)
        Imgproc.GaussianBlur(sw, sw, ZERO, 8.0)
        Imgproc.GaussianBlur(wgt, wgt, ZERO, 8.0)
        val denC = Mat()
        Core.max(wgt, Scalar(1e-6), denC)
        val sigS = Mat()
        Core.divide(sw, denC, sigS)

        // zone affidabili: sopra il 35° percentile della forza dei bordi
        val thr = pctPos(wgt, 35.0)
        val aff8 = Mat()
        Core.compare(wgt, Scalar(thr), aff8, Core.CMP_GE)
        val wf = Mat()
        aff8.convertTo(wf, F32, 1.0 / 255.0)
        val sigW = Mat()
        Core.multiply(sigS, wf, sigW)

        // propagazione lungo i bordi dell'immagine: ogni oggetto prende un valore coerente
        val rad = max(4, (0.03 * max(g.cols(), g.rows())).toInt())
        val numG = guided(g, sigW, rad, 2e-3)
        val d2 = guided(g, wf, rad, 2e-3)
        val d2c = Mat()
        Core.max(d2, Scalar(0.2), d2c)
        val s = Mat()
        Core.divide(numG, d2c, s)
        val no = Mat()
        Core.compare(d2, Scalar(0.2), no, Core.CMP_LE)
        s.setTo(Scalar(99.0), no)                       // senza evidenza di bordi: sfondo

        // opacità graduale tra tau*0.6 (opaca) e tau*1.4 (trasparente)
        val lo = tau * 0.6
        val hi = tau * 1.4
        val x = Mat()
        s.convertTo(x, F32, -1.0 / (hi - lo), hi / (hi - lo))
        smooth(x)

        // via le isole piccole
        val bin = Mat()
        Imgproc.threshold(x, bin, 0.5, 255.0, Imgproc.THRESH_BINARY)
        val bin8 = Mat()
        bin.convertTo(bin8, CvType.CV_8U)
        val kept = removeSmall(bin8, 400)
        val gate8 = Mat()
        Imgproc.dilate(kept, gate8, Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(15.0, 15.0)))
        val gate = Mat()
        gate8.convertTo(gate, F32, 1.0 / 255.0)
        Imgproc.GaussianBlur(gate, gate, ZERO, 3.0)
        Core.multiply(x, gate, x)

        val full = Mat()
        Imgproc.resize(x, full, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
        Imgproc.GaussianBlur(full, full, ZERO, 1.5)
        clip01(full)
        // contorno più secco: l'opacità graduale serve dentro gli oggetti, ma al bordo di un soggetto a fuoco
        // deve passare da 1 a 0 in pochi pixel. Curva ripida tra 0.25 e 0.75, poi un filo di sfumatura.
        full.convertTo(full, F32, 1.0 / 0.5, -0.25 / 0.5)
        smooth(full)
        Imgproc.GaussianBlur(full, full, ZERO, 1.5)
        clip01(full)
        Core.multiply(full, valid, full)

        for (m in listOf(g, ma, mb, dil, p1, p2, pf, mbc, r, r2, num, den, sig, wgt, sw, denC, sigS, aff8, wf, sigW,
            numG, d2, d2c, s, no, x, bin, bin8, kept, gate8, gate)) m.release()
        return full
    }

    // ------------------------------------------------------------------
    // Composizione
    // ------------------------------------------------------------------
    /** Sigma (a risoluzione ridotta) della gaussiana che trasforma la nitida nella sfocata dove alpha ~ 0. */
    private fun stimaBlurSfondo(a: Mat, b: Mat, aS: Mat, szS: Size): Double {
        val ga0 = gray(a)
        val gb0 = gray(b)
        val ga = Mat()
        val gb = Mat()
        Imgproc.resize(ga0, ga, szS, 0.0, 0.0, Imgproc.INTER_AREA)
        Imgproc.resize(gb0, gb, szS, 0.0, 0.0, Imgproc.INTER_AREA)
        ga0.release(); gb0.release()
        val z = Mat()
        Core.compare(aS, Scalar(0.02), z, Core.CMP_LT)
        Imgproc.erode(z, z, Mat.ones(15, 15, CvType.CV_8U))
        var bestS = 3.0                                  // valore di riserva (12 px a risoluzione piena)
        if (Core.countNonZero(z) >= 500) {
            var best = Double.MAX_VALUE
            var sg = 1.0
            while (sg < 25.0) {
                val bl = Mat()
                Imgproc.GaussianBlur(ga, bl, ZERO, sg)
                val d = Mat()
                Core.subtract(bl, gb, d)
                Core.multiply(d, d, d)
                val err = Core.mean(d, z).`val`[0]
                if (err < best) { best = err; bestS = sg }
                bl.release(); d.release()
                sg += 0.5
            }
        }
        ga.release(); gb.release(); z.release()
        return bestS
    }

    private fun componi(a: Mat, b: Mat, alpha: Mat): Mat {
        val h = a.rows()
        val w = a.cols()
        val k = 0.25
        val ws = max(8, (w * k).toInt())
        val hs = max(8, (h * k).toInt())
        val szS = Size(ws.toDouble(), hs.toDouble())
        val szF = Size(w.toDouble(), h.toDouble())

        val aS = Mat()
        Imgproc.resize(alpha, aS, szS, 0.0, 0.0, Imgproc.INTER_AREA)
        val sbS = stimaBlurSfondo(a, b, aS, szS)

        // pesi dello sfondo e fascia di transizione (a risoluzione ridotta: sono sfocature larghe)
        val rEx = max(2, Math.round(sbS).toInt())
        val aDil = Mat()
        Imgproc.dilate(aS, aDil, Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size((2 * rEx + 1).toDouble(), (2 * rEx + 1).toDouble())))
        val wbg = Mat()
        aDil.convertTo(wbg, F32, -1.0, 1.0)
        val denRaw = Mat()
        Imgproc.GaussianBlur(wbg, denRaw, ZERO, sbS)
        val denS = Mat()
        Core.max(denRaw, Scalar(1e-3), denS)
        val conf = Mat()                                  // dove manca sfondo da cui attingere, resta lo sfondo reale
        denRaw.convertTo(conf, F32, 1.0 / 0.05, 0.0)
        clip01(conf)
        val ringS = Mat()
        Imgproc.GaussianBlur(aS, ringS, ZERO, 2.5 * sbS)
        ringS.convertTo(ringS, F32, 2.0, 0.0)
        clip01(ringS)
        Core.multiply(ringS, conf, ringS)
        val ring = Mat()
        Imgproc.resize(ringS, ring, szF, 0.0, 0.0, Imgproc.INTER_LINEAR)
        val invR = Mat()
        ring.convertTo(invR, F32, -1.0, 1.0)
        val invA = Mat()
        alpha.convertTo(invA, F32, -1.0, 1.0)
        val z = Mat()
        Core.compare(alpha, Scalar(0.02), z, Core.CMP_LT)
        val zOk = Core.countNonZero(z) > 100

        val ca = ArrayList<Mat>()
        val cb = ArrayList<Mat>()
        Core.split(a, ca)
        Core.split(b, cb)
        val sL = max(3.0, 2.0 * sbS)
        val outCh = ArrayList<Mat>()
        for (c in 0 until 3) {
            // correzione tonale a bassa frequenza: la nitida prende luminosità e colore della sfocata
            val fS = Mat()
            val sS = Mat()
            Imgproc.resize(ca[c], fS, szS, 0.0, 0.0, Imgproc.INTER_AREA)
            Imgproc.resize(cb[c], sS, szS, 0.0, 0.0, Imgproc.INTER_AREA)
            Imgproc.GaussianBlur(fS, fS, ZERO, sL)
            Imgproc.GaussianBlur(sS, sS, ZERO, sL)
            Core.add(fS, Scalar(1.0 / 255.0), fS)
            Core.add(sS, Scalar(1.0 / 255.0), sS)
            val gn = Mat()
            Core.divide(sS, fS, gn)
            Core.max(gn, Scalar(0.8), gn)
            Core.min(gn, Scalar(1.25), gn)
            val gain = Mat()
            Imgproc.resize(gn, gain, szF, 0.0, 0.0, Imgproc.INTER_LINEAR)
            val fc = Mat()
            Core.multiply(ca[c], gain, fc)
            clip01(fc)

            // sfondo sintetico: nitida sfocata calcolata solo sui pixel di sfondo
            val fcS = Mat()
            Imgproc.resize(fc, fcS, szS, 0.0, 0.0, Imgproc.INTER_AREA)
            Core.multiply(fcS, wbg, fcS)
            Imgproc.GaussianBlur(fcS, fcS, ZERO, sbS)
            Core.divide(fcS, denS, fcS)
            val bs = Mat()
            Imgproc.resize(fcS, bs, szF, 0.0, 0.0, Imgproc.INTER_LINEAR)
            if (zOk) {
                val mS = Core.mean(cb[c], z).`val`[0]
                val mB = Core.mean(bs, z).`val`[0]
                if (mB > 1e-3) Core.multiply(bs, Scalar(mS / mB), bs)
            }

            // fondo = sfocata*(1-ring) + sintetico*ring ; uscita = nitida*alpha + fondo*(1-alpha)
            val t1 = Mat()
            val t2 = Mat()
            Core.multiply(cb[c], invR, t1)
            Core.multiply(bs, ring, t2)
            Core.add(t1, t2, t1)
            Core.multiply(t1, invA, t1)
            Core.multiply(fc, alpha, t2)
            Core.add(t1, t2, t1)
            clip01(t1)
            outCh.add(t1)
            for (m in listOf(fS, sS, gn, gain, fc, fcS, bs, t2)) m.release()
        }
        val out = Mat()
        Core.merge(outCh, out)
        for (m in outCh) m.release()
        for (m in ca) m.release()
        for (m in cb) m.release()
        for (m in listOf(aS, aDil, wbg, denRaw, denS, conf, ringS, ring, invR, invA, z)) m.release()
        return out
    }

    // ------------------------------------------------------------------
    // Utilità (copiate da Bokeh.kt, che non serve più)
    // ------------------------------------------------------------------
    private class Aligned(val img: Mat, val valid: Mat)

    // ------------------------------------------------------------------
    // Lettura
    // ------------------------------------------------------------------
    /** JPEG -> RGB float 0..1, lato lungo al massimo 'side'. L'EXIF non viene applicato (le tre foto hanno lo stesso). */
    internal fun decode(bytes: ByteArray, side: Int): Mat {
        val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, o)
        var ss = 1
        while (max(o.outWidth, o.outHeight) / (ss * 2) >= side) ss *= 2
        val o2 = BitmapFactory.Options().apply {
            inSampleSize = ss
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val bm = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, o2)
            ?: throw IllegalStateException("immagine illeggibile")
        val rgba = Mat()
        Utils.bitmapToMat(bm, rgba)
        bm.recycle()
        val rgb = Mat()
        Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB)
        rgba.release()
        val m = max(rgb.cols(), rgb.rows())
        val sized = Mat()
        if (m > side) {
            val s = side.toDouble() / m
            Imgproc.resize(rgb, sized, ZERO, s, s, Imgproc.INTER_AREA)
            rgb.release()
        } else rgb.copyTo(sized)
        val f = Mat()
        sized.convertTo(f, CvType.CV_32FC3, 1.0 / 255.0)
        sized.release()
        return f
    }

    private fun fit(m: Mat, ref: Mat): Mat {
        if (m.cols() == ref.cols() && m.rows() == ref.rows()) return m
        val o = Mat()
        Imgproc.resize(m, o, Size(ref.cols().toDouble(), ref.rows().toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        m.release()
        return o
    }

    // ------------------------------------------------------------------
    // Utilità
    // ------------------------------------------------------------------
    internal fun gray(rgb: Mat): Mat {
        val g = Mat()
        Imgproc.cvtColor(rgb, g, Imgproc.COLOR_RGB2GRAY)
        return g
    }

    internal fun clip01(m: Mat) {
        Core.max(m, Scalar(0.0), m)
        Core.min(m, Scalar(1.0), m)
    }

    /** 3x² - 2x³ sul valore già compreso in 0..1 (dopo il clip). */
    internal fun smooth(x: Mat) {
        clip01(x)
        val t = Mat()
        x.convertTo(t, F32, -2.0, 3.0)
        val x2 = Mat()
        Core.multiply(x, x, x2)
        Core.multiply(x2, t, x)
        t.release()
        x2.release()
    }

    private fun box(src: Mat, r: Int): Mat {
        val d = Mat()
        val k = (2 * r + 1).toDouble()
        Imgproc.boxFilter(src, d, -1, Size(k, k), ANCHOR, true, Core.BORDER_REFLECT)
        return d
    }

    /** Guided filter (He et al.), guida a un canale. */
    internal fun guided(guide: Mat, p: Mat, r: Int, eps: Double): Mat {
        val mI = box(guide, r)
        val mp = box(p, r)
        val tmp = Mat()
        val ip = Mat()
        Core.multiply(guide, p, ip)
        val cov = box(ip, r)
        Core.multiply(mI, mp, tmp)
        Core.subtract(cov, tmp, cov)
        val ii = Mat()
        Core.multiply(guide, guide, ii)
        val vr = box(ii, r)
        Core.multiply(mI, mI, tmp)
        Core.subtract(vr, tmp, vr)
        Core.add(vr, Scalar(eps), vr)
        val a = Mat()
        Core.divide(cov, vr, a)
        val b = Mat()
        Core.multiply(a, mI, tmp)
        Core.subtract(mp, tmp, b)
        val ma = box(a, r)
        val mb = box(b, r)
        Core.multiply(ma, guide, ma)
        Core.add(ma, mb, ma)
        for (m in listOf(mI, mp, tmp, ip, cov, ii, vr, a, b, mb)) m.release()
        return ma
    }

    // ------------------------------------------------------------------
    // Allineamento
    // ------------------------------------------------------------------
    /** ECC affine su immagini ridotte; con 'mask' (1 = zona da usare) allinea solo su quella. */
    private fun align(ref: Mat, img: Mat, mask: Mat?, sigma: Double, validIn: Mat?): Aligned {
        val h = ref.rows()
        val w = ref.cols()
        val fullSize = Size(w.toDouble(), h.toDouble())
        val s = min(800.0 / max(w, h), 1.0)
        val ga = gray(ref)
        val gb = gray(img)
        val a = Mat()
        val b = Mat()
        Imgproc.resize(ga, a, ZERO, s, s, Imgproc.INTER_AREA)
        Imgproc.resize(gb, b, ZERO, s, s, Imgproc.INTER_AREA)
        ga.release()
        gb.release()
        Imgproc.GaussianBlur(a, a, ZERO, sigma)
        Imgproc.GaussianBlur(b, b, ZERO, sigma)
        val mk = Mat()
        if (mask != null) {
            val ms = Mat()
            Imgproc.resize(mask, ms, Size(a.cols().toDouble(), a.rows().toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            val bin = Mat()
            Imgproc.threshold(ms, bin, 0.5, 255.0, Imgproc.THRESH_BINARY)
            bin.convertTo(mk, CvType.CV_8U)
            ms.release()
            bin.release()
        }
        val base = validIn ?: Mat.ones(h, w, F32)
        return try {
            val warp = Mat.eye(2, 3, F32)
            val crit = TermCriteria(TermCriteria.EPS + TermCriteria.COUNT, 300, 1e-7)
            Video.findTransformECC(a, b, warp, Video.MOTION_AFFINE, crit, mk, 5)
            val v = FloatArray(6)
            warp.get(0, 0, v)
            v[2] = (v[2] / s).toFloat()
            v[5] = (v[5] / s).toFloat()
            warp.put(0, 0, v)
            val flags = Imgproc.INTER_LINEAR or Imgproc.WARP_INVERSE_MAP
            val out = Mat()
            Imgproc.warpAffine(img, out, warp, fullSize, flags, Core.BORDER_REPLICATE)
            val valid = Mat()
            Imgproc.warpAffine(base, valid, warp, fullSize, flags, Core.BORDER_CONSTANT, Scalar(0.0))
            val vb = Mat()
            Imgproc.threshold(valid, vb, 0.999, 1.0, Imgproc.THRESH_BINARY)
            Imgproc.erode(vb, vb, Mat.ones(9, 9, CvType.CV_8U))
            valid.release()
            Aligned(out, vb)
        } catch (e: Exception) {
            Aligned(img, base)      // allineamento non riuscito: si usa l'immagine com'è
        } finally {
            a.release()
            b.release()
        }
    }

    // ------------------------------------------------------------------
    // Uscita
    // ------------------------------------------------------------------
    /** Ritaglia alla zona presente in tutte e tre le foto, raddrizza e comprime in JPEG. */
    internal fun encode(out: Mat, valid: Mat, ori: Int): ByteArray {
        val w = out.cols()
        val h = out.rows()
        val ok32 = Mat()
        Imgproc.threshold(valid, ok32, 0.5, 255.0, Imgproc.THRESH_BINARY)
        val ok8 = Mat()
        ok32.convertTo(ok8, CvType.CV_8U)
        val ok = ByteArray(w * h)
        ok8.get(0, 0, ok)
        ok32.release(); ok8.release()

        // si restringono i lati finché i bordi del rettangolo sono tutti validi (la zona valida è convessa)
        var t = 0
        var bt = h
        var l = 0
        var r = w
        val step = 4
        while ((bt - t) > h / 2 && (r - l) > w / 2) {
            var cT = 0; var cB = 0; var cL = 0; var cR = 0
            for (x in l until r) for (k in 0 until step) {
                if (ok[(t + k) * w + x].toInt() == 0) cT++
                if (ok[(bt - 1 - k) * w + x].toInt() == 0) cB++
            }
            for (y in t until bt) for (k in 0 until step) {
                if (ok[y * w + l + k].toInt() == 0) cL++
                if (ok[y * w + r - 1 - k].toInt() == 0) cR++
            }
            val mx = max(max(cT, cB), max(cL, cR))
            if (mx == 0) break
            when (mx) {
                cT -> t += step
                cB -> bt -= step
                cL -> l += step
                else -> r -= step
            }
        }

        val roi = out.submat(t, bt, l, r)
        val u8 = Mat()
        roi.convertTo(u8, CvType.CV_8U, 255.0)
        val rgba = Mat()
        Imgproc.cvtColor(u8, rgba, Imgproc.COLOR_RGB2RGBA)
        val bm = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(rgba, bm)
        u8.release(); rgba.release()
        val fin = if (ori % 360 != 0)
            Bitmap.createBitmap(bm, 0, 0, bm.width, bm.height, Matrix().apply { postRotate(ori.toFloat()) }, true)
        else bm
        val bos = ByteArrayOutputStream(1 shl 20)
        fin.compress(Bitmap.CompressFormat.JPEG, 95, bos)
        return bos.toByteArray()
    }
}
