package it.macrocam

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.max
import kotlin.math.min

/**
 * Bokeh da UNA foto, a livelli annidati (porting di foto_singola.py).
 *  1. si misura la sfocatura locale della foto e la si propaga lungo i bordi (mappa s);
 *  2. ogni pixel riceve un livello da 0 (a fuoco) a LIVELLI (il più lontano dal fuoco);
 *  3. il livello L viene sfocato di L/LIVELLI * [sfocatura] (disco), calcolato solo con pixel dello stesso livello o più lontani,
 *     così i colori dei soggetti vicini non sporcano lo sfondo;
 *  4. i livelli si sovrappongono dal più sfocato (sfondo) al meno sfocato, e sopra a tutti c'è la foto nitida.
 * Parametri fissi per ora: [tau] e [sfocatura] diventeranno i due cursori dell'anteprima.
 * Va chiamato fuori dal thread dell'interfaccia, dopo OpenCVLoader.initLocal().
 */
object BokehUno {
    /** Tolleranza sulla sfocatura: più alta = più cose restano nitide. */
    @Volatile var tau = 1.8
    /** Raggio massimo del disco di sfocatura, in frazione del lato lungo dell'immagine. */
    @Volatile var sfocatura = 0.065

    private const val LIVELLI = 5
    private const val LONTANO = 3.5                      // sfocatura (in multipli di tau) a cui si raggiunge l'ultimo livello
    private const val LAVORO = 1000                      // lato lungo per misurare la nitidezza
    private const val SOGLIA_BORDO = 12.0                // gradiente minimo (su 255) perché un bordo conti: sotto è rumore
    private val LATI = intArrayOf(2400, 1600, 1200)      // lato lungo di lavoro; se manca memoria si riprova più piccolo
    private val F32 = CvType.CV_32F
    private val ZERO = Size(0.0, 0.0)
    private val ANCHOR = Point(-1.0, -1.0)

    fun process(jpeg: ByteArray, ori: Int): ByteArray {
        Core.setNumThreads(2)
        var last: Throwable? = null
        for (side in LATI) {
            try {
                return run(jpeg, ori, side)
            } catch (e: Throwable) {       // anche OutOfMemoryError: si riprova a risoluzione minore
                last = e
                System.gc()
            }
        }
        throw RuntimeException(last?.message ?: "elaborazione non riuscita", last)
    }

    private fun run(jpeg: ByteArray, ori: Int, side: Int): ByteArray {
        val img = BokehDue.decode(jpeg, side)               // RGB float 0..1
        val s = mappaS(img)
        val out = renderizza(img, s)
        val valid = Mat.ones(img.rows(), img.cols(), F32)   // nessun bordo vuoto: la foto non viene spostata
        val bytes = BokehDue.encode(out, valid, ori)
        for (m in listOf(img, s, out, valid)) m.release()
        return bytes
    }

    // ------------------------------------------------------------------
    // Analisi (si fa una volta sola): mappa della sfocatura locale, a risoluzione di lavoro
    // ------------------------------------------------------------------
    private fun mappaS(a: Mat): Mat {
        val h = a.rows()
        val w = a.cols()
        val sc = min(LAVORO.toDouble() / max(w, h), 1.0)
        val g0 = BokehDue.gray(a)
        val g = Mat()
        Imgproc.resize(g0, g, ZERO, sc, sc, Imgproc.INTER_AREA)
        g0.release()

        // sfocatura del bordo dal rapporto dei gradienti a due livelli (sa = 1, sb = 2)
        val ma = BokehDue.grad(g, 1.0)
        val mb = BokehDue.grad(g, 2.0)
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
        val thr = BokehDue.pctPos(wgt, 35.0)
        val aff8 = Mat()
        Core.compare(wgt, Scalar(thr), aff8, Core.CMP_GE)
        val wf = Mat()
        aff8.convertTo(wf, F32, 1.0 / 255.0)
        val sigW = Mat()
        Core.multiply(sigS, wf, sigW)

        // propagazione lungo i bordi dell'immagine: ogni oggetto prende un valore coerente
        val rad = max(4, (0.03 * max(g.cols(), g.rows())).toInt())
        val numG = BokehDue.guided(g, sigW, rad, 2e-3)
        val d2 = BokehDue.guided(g, wf, rad, 2e-3)
        val d2c = Mat()
        Core.max(d2, Scalar(0.2), d2c)
        val s = Mat()
        Core.divide(numG, d2c, s)
        val no = Mat()
        Core.compare(d2, Scalar(0.2), no, Core.CMP_LE)
        s.setTo(Scalar(99.0), no)                       // senza evidenza di bordi: sfondo
        for (m in listOf(g, ma, mb, dil, p1, p2, pf, mbc, r, r2, num, den, sig, wgt, sw, denC, sigS, aff8, wf, sigW, numG, d2, d2c, no)) m.release()
        return s
    }

    // ------------------------------------------------------------------
    // Opacità della foto nitida da s e dalla tolleranza
    // ------------------------------------------------------------------
    private fun alphaDa(s: Mat, w: Int, h: Int): Mat {
        // opacità graduale tra tau*0.6 (opaca) e tau*1.4 (trasparente)
        val lo = tau * 0.6
        val hi = tau * 1.4
        val x = Mat()
        s.convertTo(x, F32, -1.0 / (hi - lo), hi / (hi - lo))
        BokehDue.smooth(x)

        // via le isole piccole
        val bin = Mat()
        Imgproc.threshold(x, bin, 0.5, 255.0, Imgproc.THRESH_BINARY)
        val bin8 = Mat()
        bin.convertTo(bin8, CvType.CV_8U)
        val kept = BokehDue.removeSmall(bin8, 400)
        val gate8 = Mat()
        Imgproc.dilate(kept, gate8, Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(15.0, 15.0)))
        val gate = Mat()
        gate8.convertTo(gate, F32, 1.0 / 255.0)
        Imgproc.GaussianBlur(gate, gate, ZERO, 3.0)
        Core.multiply(x, gate, x)

        val full = Mat()
        Imgproc.resize(x, full, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
        Imgproc.GaussianBlur(full, full, ZERO, 1.5)
        BokehDue.clip01(full)
        // contorno più secco: l'opacità graduale serve dentro gli oggetti, ma al bordo di un soggetto a fuoco
        // deve passare da 1 a 0 in pochi pixel. Curva ripida tra 0.25 e 0.75, poi un filo di sfumatura.
        full.convertTo(full, F32, 1.0 / 0.5, -0.25 / 0.5)
        BokehDue.smooth(full)
        Imgproc.GaussianBlur(full, full, ZERO, 1.5)
        BokehDue.clip01(full)
        for (m in listOf(x, bin, bin8, kept, gate8, gate)) m.release()
        return full
    }

    // ------------------------------------------------------------------
    // Livelli annidati di sfocatura
    // ------------------------------------------------------------------
    private fun disco(r0: Double): Mat {
        val r = max(1, Math.round(r0).toInt())
        val d = 2 * r + 1
        val data = FloatArray(d * d)
        var sum = 0f
        for (y in -r..r) for (x in -r..r) {
            val v = (r + 0.5 - Math.sqrt((x * x + y * y).toDouble())).coerceIn(0.0, 1.0).toFloat()
            data[(y + r) * d + (x + r)] = v
            sum += v
        }
        for (i in data.indices) data[i] = data[i] / sum
        val m = Mat(d, d, F32)
        m.put(0, 0, data)
        return m
    }

    private fun filtra(src: Mat, kernel: Mat): Mat {
        val dst = Mat()
        Imgproc.filter2D(src, dst, -1, kernel, ANCHOR, 0.0, Core.BORDER_REFLECT)
        return dst
    }

    private fun tre(m: Mat): Mat {                          // da 1 a 3 canali identici
        val o = Mat()
        Core.merge(listOf(m, m, m), o)
        return o
    }

    private fun renderizza(img: Mat, s: Mat): Mat {
        val h = img.rows()
        val w = img.cols()
        val n = LIVELLI.toDouble()
        val alpha = alphaDa(s, w, h)
        val k = 0.25
        val ws = max(8, (w * k).toInt())
        val hs = max(8, (h * k).toInt())
        val szS = Size(ws.toDouble(), hs.toDouble())
        val szF = Size(w.toDouble(), h.toDouble())
        val aS = Mat()
        Imgproc.resize(alpha, aS, szS, 0.0, 0.0, Imgproc.INTER_AREA)
        val sS = Mat()
        Imgproc.resize(s, sS, szS, 0.0, 0.0, Imgproc.INTER_LINEAR)

        // livello continuo da 0 (a fuoco) a N (lontano)
        val lc = Mat()
        sS.convertTo(lc, F32, n / ((LONTANO - 1.0) * tau), -n / (LONTANO - 1.0))
        Core.max(lc, Scalar(0.0), lc)
        Core.min(lc, Scalar(n), lc)
        // zone senza dettaglio (s = 99: parete liscia, ombra) non hanno una misura: ereditano il livello dai vicini
        val v8 = Mat()
        Core.compare(sS, Scalar(90.0), v8, Core.CMP_LT)
        val v = Mat()
        v8.convertTo(v, F32, 1.0 / 255.0)
        val sg = max(6.0, 0.03 * max(ws, hs))
        val lv0 = Mat()
        Core.multiply(lc, v, lv0)
        Imgproc.GaussianBlur(lv0, lv0, ZERO, sg)
        val vb = Mat()
        Imgproc.GaussianBlur(v, vb, ZERO, sg)
        val vbC = Mat()
        Core.max(vb, Scalar(1e-3), vbC)
        val lf = Mat()
        Core.divide(lv0, vbC, lf)
        val poco = Mat()
        Core.compare(vb, Scalar(0.02), poco, Core.CMP_LE)
        lf.setTo(Scalar(n * 0.5), poco)
        val nonVal = Mat()
        Core.compare(v, Scalar(0.0), nonVal, Core.CMP_LE)
        lf.copyTo(lc, nonVal)
        Imgproc.GaussianBlur(lc, lc, ZERO, max(3.0, 0.012 * max(ws, hs)))     // niente gradini tra un livello e l'altro
        val invA = Mat()
        aS.convertTo(invA, F32, -1.0, 1.0)
        Core.multiply(lc, invA, lc)                                           // dove è nitido: livello 0

        val small = Mat()
        Imgproc.resize(img, small, szS, 0.0, 0.0, Imgproc.INTER_AREA)
        val raggio = sfocatura * max(ws, hs)
        val strati = ArrayList<Mat>()                                         // indice 0 non usato
        strati.add(Mat())
        for (lv in 1..LIVELLI) {
            val rad = raggio * lv / n
            val vic8 = Mat()
            Core.compare(lc, Scalar(lv - 0.5), vic8, Core.CMP_LT)             // pixel più vicini al fuoco di questo livello
            val vic = Mat()
            vic8.convertTo(vic, F32, 1.0 / 255.0)
            val rex = max(1, Math.round(0.5 * rad).toInt())
            Imgproc.dilate(vic, vic, Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size((2 * rex + 1).toDouble(), (2 * rex + 1).toDouble())))
            val peso = Mat()
            vic.convertTo(peso, F32, -1.0, 1.0)
            val ker = disco(rad)
            val den = filtra(peso, ker)
            val peso3 = tre(peso)
            val pesato = Mat()
            Core.multiply(small, peso3, pesato)
            val num = filtra(pesato, ker)
            val denC = Mat()
            Core.max(den, Scalar(1e-3), denC)
            val bn = Mat()
            val denC3 = tre(denC)
            Core.divide(num, denC3, bn)
            val conf = Mat()
            den.convertTo(conf, F32, 1.0 / 0.05, 0.0)
            BokehDue.clip01(conf)
            val conf3 = tre(conf)
            val sempl = filtra(small, ker)                                    // senza sorgenti: sfocatura semplice
            val inv3 = Mat()
            conf3.convertTo(inv3, F32, -1.0, 1.0)
            Core.multiply(bn, conf3, bn)
            Core.multiply(sempl, inv3, sempl)
            Core.add(bn, sempl, bn)
            strati.add(bn)
            for (m in listOf(vic8, vic, peso, ker, den, peso3, pesato, num, denC, denC3, conf, conf3, sempl, inv3)) m.release()
        }
        // dal livello più sfocato (tutta l'immagine) al meno sfocato; ogni livello copre i pixel con sfocatura <= lv
        val c = strati[LIVELLI].clone()
        for (lv in LIVELLI - 1 downTo 1) {
            val m = Mat()
            lc.convertTo(m, F32, -1.0, lv + 1.0)
            BokehDue.clip01(m)
            val m3 = tre(m)
            val diff = Mat()
            Core.subtract(strati[lv], c, diff)
            Core.multiply(diff, m3, diff)
            Core.add(c, diff, c)
            m.release(); m3.release(); diff.release()
        }
        val cu = Mat()
        Imgproc.resize(c, cu, szF, 0.0, 0.0, Imgproc.INTER_LINEAR)
        // sopra a tutto la foto nitida, con la sua opacità
        val a3 = tre(alpha)
        val d = Mat()
        Core.subtract(img, cu, d)
        Core.multiply(d, a3, d)
        val out = Mat()
        Core.add(cu, d, out)
        for (m in strati) m.release()
        for (m in listOf(alpha, aS, sS, lc, v8, v, lv0, vb, vbC, lf, poco, nonVal, invA, small, c, cu, a3, d)) m.release()
        return out
    }
}
