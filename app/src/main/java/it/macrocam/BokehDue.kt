package it.macrocam

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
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
    /** Tolleranza sulla sfocatura: più alta = più cose restano nitide. 1.0 è il valore di partenza. */
    @Volatile var tau = 1.0

    private const val LAVORO = 1000                      // lato lungo per misurare la nitidezza
    private val LATI = intArrayOf(2400, 1600, 1200)      // lato lungo di lavoro; se manca memoria si riprova più piccolo
    private val F32 = CvType.CV_32F
    private val ZERO = Size(0.0, 0.0)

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
        val a0 = BokehProcessor.decode(sharpJ, side)
        val b = BokehProcessor.fit(BokehProcessor.decode(blurJ, side), a0)
        // la nitida (più piccola) viene portata sul riferimento della sfocata (più grande): niente bordi vuoti
        val al = BokehProcessor.align(b, a0, null, 6.0, null)
        if (al.img !== a0) a0.release()
        val a = al.img
        val valid = al.valid
        val alpha = alphaFuoco(a, valid)
        val out = componi(a, b, alpha)
        val bytes = BokehProcessor.encode(out, valid, ori)
        for (m in listOf(alpha, a, b, valid, out)) m.release()
        return bytes
    }

    // ------------------------------------------------------------------
    // Opacità della foto nitida
    // ------------------------------------------------------------------
    private fun grad(g: Mat, s: Double): Mat {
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
    private fun pctPos(m: Mat, p: Double): Double {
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
    private fun removeSmall(bin8: Mat, minArea: Int): Mat {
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
        val g0 = BokehProcessor.gray(a)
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
        Core.compare(ma, Scalar(6.0 / 255.0), p2, Core.CMP_GT)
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
        val numG = BokehProcessor.guided(g, sigW, rad, 2e-3)
        val d2 = BokehProcessor.guided(g, wf, rad, 2e-3)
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
        BokehProcessor.smooth(x)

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
        BokehProcessor.clip01(full)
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
        val ga0 = BokehProcessor.gray(a)
        val gb0 = BokehProcessor.gray(b)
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
        val wbg = Mat()
        aS.convertTo(wbg, F32, -1.0, 1.0)
        val denS = Mat()
        Imgproc.GaussianBlur(wbg, denS, ZERO, sbS)
        Core.max(denS, Scalar(1e-3), denS)
        val ringS = Mat()
        Imgproc.GaussianBlur(aS, ringS, ZERO, 2.5 * sbS)
        ringS.convertTo(ringS, F32, 2.0, 0.0)
        BokehProcessor.clip01(ringS)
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
            BokehProcessor.clip01(fc)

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
            BokehProcessor.clip01(t1)
            outCh.add(t1)
            for (m in listOf(fS, sS, gn, gain, fc, fcS, bs, t2)) m.release()
        }
        val out = Mat()
        Core.merge(outCh, out)
        for (m in outCh) m.release()
        for (m in ca) m.release()
        for (m in cb) m.release()
        for (m in listOf(aS, wbg, denS, ringS, ring, invR, invA, z)) m.release()
        return out
    }
}
