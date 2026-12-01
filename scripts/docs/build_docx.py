"""Genera el informe t?cnico de Ma?zVision alineado con la Gu?a Oficial
del Proyecto Final Integrador (ABP-FBC), TEL420 - Sistemas Paralelos.

Uso:
    .\\.venv\\Scripts\\python.exe -B scripts/docs/build_docx.py
Salida:
    docs/MaizVision_Informe.docx
"""
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "MaizVision_Informe.docx"

DARK = RGBColor(0x1B, 0x3A, 0x2B)
GRAY = RGBColor(0x44, 0x44, 0x44)
LIGHT = "EAF2EC"


def set_font(run, name="Times New Roman", size=11, bold=False, italic=False, color=None):
    run.font.name = name
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn("w:ascii"), name)
    rFonts.set(qn("w:hAnsi"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def style_setup(doc):
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal.font.size = Pt(11)
    pf = normal.paragraph_format
    pf.space_after = Pt(6)
    pf.space_before = Pt(0)
    pf.line_spacing = 1.15
    for i, size in [(1, 14), (2, 12), (3, 11)]:
        h = doc.styles[f"Heading {i}"]
        h.font.name = "Times New Roman"
        h._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
        h._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.color.rgb = DARK
        h.paragraph_format.space_before = Pt(10 if i == 1 else 6)
        h.paragraph_format.space_after = Pt(4)
    if "CodeBlock" not in [s.name for s in doc.styles]:
        s = doc.styles.add_style("CodeBlock", WD_STYLE_TYPE.PARAGRAPH)
        s.font.name = "Consolas"
        s._element.rPr.rFonts.set(qn("w:ascii"), "Consolas")
        s._element.rPr.rFonts.set(qn("w:hAnsi"), "Consolas")
        s.font.size = Pt(8.5)
        s.paragraph_format.space_after = Pt(0)
        s.paragraph_format.space_before = Pt(0)
        s.paragraph_format.left_indent = Cm(0.4)
    if "CaptionSmall" not in [s.name for s in doc.styles]:
        s = doc.styles.add_style("CaptionSmall", WD_STYLE_TYPE.PARAGRAPH)
        s.font.name = "Times New Roman"
        s.font.size = Pt(9)
        s.font.italic = True
        s.paragraph_format.space_after = Pt(8)


def shade(paragraph, fill=LIGHT):
    pPr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    pPr.append(shd)


def set_cell_shading(cell, fill):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def p(doc, text="", style="Normal", align=None, indent=None, space_after=None, space_before=None):
    para = doc.add_paragraph(style=style)
    if align is not None:
        para.alignment = align
    if indent is not None:
        para.paragraph_format.left_indent = indent
    if space_after is not None:
        para.paragraph_format.space_after = Pt(space_after)
    if space_before is not None:
        para.paragraph_format.space_before = Pt(space_before)
    if text:
        add_md_runs(para, text)
    return para


def add_md_runs(paragraph, text):
    # Minimal inline markdown: **bold**, `code`, *italic*
    import re
    token_re = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\*[^*]+?\*)")
    for tok in token_re.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            set_font(paragraph.add_run(tok[2:-2]), bold=True)
        elif tok.startswith("`") and tok.endswith("`"):
            set_font(paragraph.add_run(tok[1:-1]), name="Consolas", size=9.5)
        elif tok.startswith("*") and tok.endswith("*") and not tok.startswith("**"):
            set_font(paragraph.add_run(tok[1:-1]), italic=True)
        else:
            set_font(paragraph.add_run(tok))


def code_block(doc, lines):
    for line in lines:
        para = doc.add_paragraph(line if line else " ", style="CodeBlock")
        shade(para, "F5F5F5")


def add_table(doc, rows, caption=None):
    if not rows:
        return None
    cols = max(len(r) for r in rows)
    norm = [r + [""] * (cols - len(r)) for r in rows]
    table = doc.add_table(rows=len(norm), cols=cols)
    table.style = "Light List Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for i, row in enumerate(norm):
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.text = ""
            para = cell.paragraphs[0]
            para.paragraph_format.space_after = Pt(2)
            add_md_runs(para, str(val))
            if i == 0:
                set_cell_shading(cell, "1B3A2B")
                for run in para.runs:
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                    run.bold = True
                    run.font.size = Pt(9.5)
            else:
                for run in para.runs:
                    run.font.size = Pt(9.5)
    if caption:
        cap = p(doc, caption, style="CaptionSmall", align=WD_ALIGN_PARAGRAPH.CENTER)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def bullet(doc, text, level=0):
    para = doc.add_paragraph(style="List Bullet")
    para.paragraph_format.left_indent = Cm(0.6 + level * 0.6)
    para.paragraph_format.space_after = Pt(2)
    add_md_runs(para, text)
    return para


def numbered(doc, text):
    para = doc.add_paragraph(style="List Number")
    para.paragraph_format.space_after = Pt(2)
    add_md_runs(para, text)
    return para


def page_number(paragraph):
    run = paragraph.add_run()
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "end")
    run._r.extend([fldChar1, instrText, fldChar2])
    set_font(run, size=10)


def add_toc(doc):
    para = doc.add_paragraph()
    run = para.add_run()
    fldChar1 = OxmlElement("w:fldChar"); fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText"); instrText.set(qn("xml:space"), "preserve")
    instrText.text = 'TOC \\o "1-3" \\h \\z \\u'
    fldCharSep = OxmlElement("w:fldChar"); fldCharSep.set(qn("w:fldCharType"), "separate")
    fldChar2 = OxmlElement("w:fldChar"); fldChar2.set(qn("w:fldCharType"), "end")
    r2 = OxmlElement("w:r")
    t = OxmlElement("w:t"); t.text = "Actualice este ?ndice en Word: seleccione todo (Ctrl+E) y presione F9."
    r2.append(t)
    run._r.extend([fldChar1, instrText, fldCharSep])
    para._p.extend([r2, fldChar2._r if False else fldChar2])
    # simpler: rebuild
    para.clear()
    run = para.add_run()
    for node in [fldChar1, instrText, fldCharSep]:
        run._r.append(node)
    run2 = para.add_run("Actualice este ?ndice en Word: seleccione todo (Ctrl+E) y presione F9.")
    set_font(run2, size=10, italic=True, color=GRAY)
    run3 = para.add_run()
    run3._r.append(fldChar2)


# --------------------------- Content ---------------------------

def cover(doc):
    for _ in range(2):
        p(doc, "")
    p(doc, "UNIVERSIDAD AUT?NOMA \"JUAN MISAEL SARACHO\"", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=0)
    p(doc, "FACULTAD DE CIENCIAS INTEGRADAS DE YACUIBA", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=0)
    p(doc, "CARRERA DE INGENIER?A INFORM?TICA - 8.? SEMESTRE", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=12)
    p(doc, "")
    t = p(doc, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    set_font(t.add_run("Ma?zVision"), size=30, bold=True, color=DARK)
    p(doc, "Sistema distribuido de visi?n artificial para la detecci?n de enfermedades en hojas de ma?z",
      align=WD_ALIGN_PARAGRAPH.CENTER, space_after=0)
    p(doc, "Proyecto Final Integrador (ABP-FBC)", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=18)
    info = [
        ["Asignatura", "TEL420 - Sistemas Paralelos"],
        ["Docente", "Ing. Elias Cassal Baldiviezo"],
        ["Modalidad", "Aprendizaje Basado en Proyectos (ABP) / Formaci?n Basada en Competencias (FBC)"],
        ["L?nea tem?tica", "Visi?n Artificial Distribuida para Sanidad Vegetal (Gran Chaco / Yacuiba)"],
        ["Equipo", "[Completar nombres de los integrantes - m?x. 3]"],
        ["Fecha", date.today().strftime("%d/%m/%Y")],
        ["Repositorio", "https://github.com/BrayanIribe/vision_artificial_proyect"],
    ]
    add_table(doc, [["Campo", "Detalle"]] + info)
    note = p(doc, "Nota: reemplace los campos entre corchetes antes de la entrega final.",
             align=WD_ALIGN_PARAGRAPH.CENTER)
    for r in note.runs: set_font(r, size=9, italic=True, color=GRAY)
    doc.add_page_break()


def abstract_section(doc):
    doc.add_heading("Resumen", 1)
    p(doc, "Ma?zVision es un prototipo de visi?n artificial distribuida para el diagn?stico de enfermedades en hojas de ma?z, desarrollado como proyecto integrador de Sistemas Paralelos. El sistema aborda un problema de sanidad vegetal relevante para la agricultura del Gran Chaco: la detecci?n temprana de roya com?n, mancha gris, tiz?n foliar, virus del rayado y la distinci?n de hojas sanas. La arquitectura se despliega en un cl?ster contenerizado con Docker Compose y tres nodos (master, worker1, worker2) comunicados por OpenMPI y SSH sin contrase?a. El pipeline de c?mara procesa fotogramas en cadena: el Master recibe la imagen por HTTP, Worker1 ejecuta el detector YOLO11n y el verificador binario MobileNetV3, y Worker2 clasifica la enfermedad con MobileNetV3-Small sobre ONNX Runtime. La interfaz React muestra el resultado en vivo. En la evaluaci?n sobre 15 fotograf?as reservadas aportadas por el usuario, el clasificador mejor? de 10/15 a 13/15 aciertos y el detector pas? de 11/15 a 15/15 hojas localizadas; en controles hist?ricos alcanz? 46/48 diagn?sticos correctos de mancha gris y 0/25 falsos diagn?sticos en otras especies. El sistema se presenta como piloto acad?mico, no como herramienta agron?mica de campo.")
    doc.add_heading("Abstract", 1)
    p(doc, "Ma?zVision is a distributed computer-vision prototype for maize leaf disease diagnosis, developed as the final integrator project for Parallel Systems. It addresses a plant-health problem relevant to agriculture in the Gran Chaco by detecting common rust, gray leaf spot, leaf blight, maize streak virus, and healthy leaves. The system is deployed on a Docker Compose containerized cluster with three nodes (master, worker1, worker2) connected through OpenMPI and passwordless SSH. The camera pipeline processes frames as a task pipeline: the Master receives images over HTTP, Worker1 runs the YOLO11n leaf detector and a MobileNetV3 binary verifier, and Worker2 classifies the disease with MobileNetV3-Small through ONNX Runtime. A React interface displays live results. On 15 reserved user-provided photos, the classifier improved from 10/15 to 13/15 correct predictions and the detector from 11/15 to 15/15 localized leaves; historical controls reached 46/48 correct gray leaf spot diagnoses and 0/25 false maize diagnoses on other species. The system is presented as an academic pilot, not a field agronomic tool.")


def section_intro(doc):
    doc.add_heading("1. Introducci?n y contextualizaci?n regional", 1)
    p(doc, "La producci?n de ma?z en Yacuiba y el Gran Chaco chaque?o est? expuesta a estr?s h?drico, variabilidad clim?tica y presi?n fitosanitaria. El diagn?stico tard?o de enfermedades foliares puede reducir el rendimiento, aumentar el costo de aplicaci?n de agroqu?micos y provocar p?rdidas productivas. Una herramienta de apoyo visual, ejecutada cerca del productor y con respuesta r?pida, puede ayudar a priorizar la revisi?n agron?mica en campo.")
    p(doc, "El problema computacional no es solo clasificar una imagen aislada: una c?mara en vivo genera fotogramas de forma continua, cada fotograma debe pasar por control de calidad, localizaci?n de hoja, verificaci?n de que sea ma?z y clasificaci?n de enfermedad. Estas etapas tienen costos distintos y pueden ejecutarse como un flujo distribuido para separar responsabilidades y evitar que la interfaz se bloquee mientras el modelo infiere.")
    p(doc, "Ma?zVision se enmarca en la l?nea tem?tica **Visi?n Artificial Distribuida para Sanidad Vegetal**. Su aporte es un prototipo reproducible que integra captura web, API HTTP, contenedores Docker, comunicaci?n MPI, modelos ONNX y evaluaci?n cuantitativa. La pertinencia regional est? en el tipo de cultivo y el problema fitosanitario; la validaci?n agron?mica de campo queda declarada como trabajo pendiente.")


def section_marco(doc):
    doc.add_heading("2. Marco te?rico y estado del arte", 1)
    doc.add_heading("2.1 Taxonom?a de Flynn y modelo de memoria", 2)
    p(doc, "La soluci?n combina varios modelos de ejecuci?n. La inferencia ONNX puede usar hilos internos (memoria compartida, an?loga a MIMD en CPU multicore). La versi?n MPI del proyecto usa memoria distribuida por procesos: cada rank tiene su propio espacio de memoria y se comunica por mensajes. El pipeline de c?mara implementa paralelismo de tareas en tuber?a (task parallelism): Master, Worker1 y Worker2 procesan etapas distintas de fotogramas consecutivos.")
    add_table(doc, [
        ["Componente", "Modelo", "Memoria", "Mecanismo"],
        ["ONNX Runtime en un nodo", "Paralelo local", "Compartida", "Hilos internos / OpenMP configurable"],
        ["Clasificaci?n masiva Hito 2", "SPMD master-worker", "Distribuida", "MPI_Scatterv / MPI_Gatherv / MPI_Reduce"],
        ["Pipeline c?mara Fase 27", "Pipeline de tareas", "Distribuida + local", "MPI_Send/MPI_Recv entre 3 ranks persistentes"],
        ["Interfaz React", "As?ncrona", "Proceso navegador", "Captura de v?deo, fetch HTTP, render"],
    ], "Tabla 1. Modelos de c?mputo aplicados en Ma?zVision.")

    doc.add_heading("2.2 MPI y contenedores", 2)
    p(doc, "MPI (Message Passing Interface) es el est?ndar usado para comunicaci?n entre procesos en memoria distribuida. En Ma?zVision, OpenMPI se ejecuta dentro de contenedores Docker conectados por una red bridge. El master coordina la ejecuci?n por SSH sin contrase?a hacia worker1 y worker2. La contenerizaci?n permite empaquetar dependencias, fijar rutas y reproducir el despliegue con `docker compose up`.")

    doc.add_heading("2.3 Visi?n artificial aplicada", 2)
    p(doc, "El sistema usa tres niveles de decisi?n. Primero, un control heur?stico descarta im?genes borrosas, oscuras, sobreexpuestas o sin suficiente ?rea verde. Segundo, YOLO11n detecta la regi?n de hoja y un clasificador binario MobileNetV3 verifica si la regi?n corresponde a ma?z. Tercero, un clasificador MobileNetV3-Small de 5 clases asigna el diagn?stico. Esta descomposici?n reduce falsos positivos: el clasificador de enfermedades no se ejecuta si la entrada no parece una hoja de ma?z.")

    doc.add_heading("2.4 M?tricas de rendimiento", 2)
    p(doc, "El speedup se define como S_p = T_1 / T_p, donde T_1 es el tiempo secuencial y T_p el tiempo paralelo con p unidades de ejecuci?n. La eficiencia es E_p = S_p / p. La Ley de Amdahl modela la aceleraci?n m?xima cuando el tama?o del problema es fijo; la Ley de Gustafson modela la escalabilidad cuando el problema crece con los recursos. En este proyecto las m?tricas se interpretan con cautela porque los nodos son contenedores sobre el mismo equipo f?sico y el overhead de comunicaci?n MPI puede dominar cargas peque?as.")


def section_arquitectura(doc):
    doc.add_heading("3. Dise?o de la arquitectura e infraestructura", 1)
    p(doc, "El despliegue usa Docker Compose sobre un equipo host Windows con Docker Desktop/WSL2. La red `maizvision_net` (172.28.0.0/24) conecta los contenedores. El volumen compartido `maizvision_cluster_shared` contiene los modelos, binarios y artefactos en `/cluster/fase27`. El repositorio se monta en solo lectura en `/workspace/maizvision` dentro del master.")
    add_table(doc, [
        ["Nodo", "Rol", "CPU", "RAM", "Puerto/servicio"],
        ["master", "HTTP 8000/8011, coordinaci?n MPI, despacho", "2.0", "1 GB", "8000, 8011, 22"],
        ["worker1", "YOLO hoja + gate binario ma?z/no ma?z", "1.0", "512 MB", "22"],
        ["worker2", "Clasificador 5 enfermedades", "1.0", "512 MB", "22"],
        ["ssh-init", "Genera e instala claves SSH", "1.0", "256 MB", "one-shot"],
    ], "Tabla 2. Configuraci?n del cl?ster definida en compose.yaml.")

    p(doc, "El pipeline de c?mara es persistente: los 3 ranks MPI se inician una vez y permanecen cargados. Esto evita el costo observado en la modalidad legacy por petici?n, donde `mpirun` recargaba binarios y modelos en cada solicitud.")
    add_table(doc, [
        ["Etapa", "Nodo", "Entrada", "Salida"],
        ["Recepci?n HTTP", "Master", "JPEG desde navegador", "Fotograma en cola"],
        ["Preproceso + detecci?n", "Worker1", "Fotograma decodificado", "ROI hoja, score YOLO, gate binario, tensor"],
        ["Clasificaci?n", "Worker2", "Tensor 1x3x224x224", "Clase, confianza, probabilidades"],
        ["Respuesta", "Master", "Resultado MPI", "JSON para React"],
    ], "Tabla 3. Flujo del pipeline de c?mara.")

    code_block(doc, [
        "# Levantar cl?ster",
        "docker compose up -d --build",
        "",
        "# Verificar salud",
        "docker compose ps",
        "curl http://127.0.0.1:8000/health",
        "",
        "# Iniciar pipeline de c?mara (8011)",
        "docker compose exec -d -u mpiuser master bash /workspace/maizvision/scripts/backend/run_new76.sh",
    ])


def section_implementacion(doc):
    doc.add_heading("4. Implementaci?n algor?tmica paralela", 1)
    doc.add_heading("4.1 Versi?n secuencial de referencia", 2)
    p(doc, "El proyecto conserva una l?nea secuencial y de benchmark para comparar. En el Hito 2, la clasificaci?n Nearest Centroid se implement? primero en secuencial y luego en OpenMP, MPI e h?brido. En inferencia de im?genes, la modalidad secuencial usa un solo proceso con ONNX Runtime y sirve como base de comparaci?n para OpenMP/MPI/h?brido, aunque el pipeline de c?mara es una arquitectura distinta orientada a fotogramas continuos.")

    doc.add_heading("4.2 OpenMP: memoria compartida", 2)
    p(doc, "OpenMP se usa para paralelizar bucles de clasificaci?n y para controlar hilos internos de ONNX Runtime. La directiva relevante en la clasificaci?n masiva fue `#pragma omp parallel for` con control de variables privadas y reducci?n de contadores. El resultado debe ser equivalente al secuencial; en la campa?a Fase 25 no hubo cambios de clase ni faltantes.")

    doc.add_heading("4.3 MPI: memoria distribuida", 2)
    p(doc, "En la clasificaci?n distribuida, el rank 0 genera datos, entrena centroides, reparte bloques y re?ne predicciones. Se emplean `MPI_Bcast` para centroides/dimensiones, `MPI_Scatterv` para distribuir caracter?sticas, `MPI_Gatherv` para reunir etiquetas, `MPI_Reduce` para tiempos m?ximos y `MPI_Wtime` para medici?n. En el pipeline de c?mara se usan comunicaciones punto a punto persistentes entre Master, Worker1 y Worker2; el resultado incluye la procedencia por rank y el tiempo por etapa.")
    code_block(doc, [
        "// Esquema simplificado del pipeline MPI",
        "Master  -> MPI_Send(frame,tensor metadata) -> Worker1",
        "Worker1 -> MPI_Send(roi tensor, gate scores) -> Worker2",
        "Worker2 -> MPI_Send(class, probs, timings) -> Master",
        "Master  -> HTTP JSON response -> React",
    ])

    doc.add_heading("4.4 Sincronizaci?n y correcci?n", 2)
    p(doc, "Las condiciones de carrera se evitan al no compartir memoria entre ranks MPI; cada proceso opera sobre su buffer. En OpenMP, las variables de acumulaci?n usan reducci?n o se mantienen privadas. El pipeline de c?mara usa una cola acotada y un l?mite de fotogramas en vuelo para no saturar memoria. La correcci?n se verifica comparando predicciones con la referencia secuencial y mediante pruebas CTest/cluster verify.")


def section_resultados(doc):
    doc.add_heading("5. Resultados experimentales y an?lisis de rendimiento", 1)
    p(doc, "Se presentan dos grupos de evidencia: (A) benchmarks de clasificaci?n masiva del Hito 2/Fase 25, ?tiles para analizar speedup y eficiencia; y (B) evaluaci?n del pipeline de visi?n con las 76 fotograf?as nuevas, ?til para medir calidad del diagn?stico y comportamiento ante rechazo.")

    doc.add_heading("5.1 Benchmark de clasificaci?n masiva (Fase 25, campa?a B)", 2)
    p(doc, "La campa?a B es la tabla final del benchmark de inferencia sobre 412 im?genes del manifiesto de clasificaci?n, con 3 repeticiones, warmup descartado y equivalencia de predicciones verificada. Se conserva la campa?a A como evidencia de variabilidad.")
    add_table(doc, [
        ["Modalidad", "Media (ms)", "CV (%)", "Throughput (img/s)", "Speedup", "Eficiencia", "RSS m?x. (KB)"],
        ["Secuencial (1 hilo ONNX)", "4399.33", "10.54", "94.31", "1.000", "1.000 (p=1)", "98608"],
        ["OpenMP (2 hilos)", "3358.55", "12.37", "123.85", "1.310", "0.655 (p=2)", "108729"],
        ["MPI (3 rangos)", "2509.21", "7.15", "164.75", "1.753", "0.584 (p=3)", "109189"],
        ["H?brida (3 rangos x 2 hilos)", "2661.69", "1.25", "154.81", "1.653", "0.275 (p=6)", "116941"],
    ], "Tabla 4. Fase 25 campa?a B. Fuente: results/inference/fase25_global_20261111/combined_summary.md.")
    p(doc, "Interpretaci?n: MPI obtuvo el mejor speedup en esta campa?a (1.753x) con eficiencia 0.584. La h?brida tuvo speedup cercano pero eficiencia baja (0.275) porque usa 6 unidades l?gicas para una ganancia menor que MPI. OpenMP mejora al secuencial, pero no escala linealmente. No se declara causalidad frente a Fase 18 porque fueron ejecuciones independientes.")

    doc.add_heading("5.2 Benchmark sint?tico Hito 2 (Nearest Centroid)", 2)
    p(doc, "El benchmark sint?tico de Nearest Centroid mostr? el l?mite del overhead de comunicaci?n: con cargas peque?as, `MPI_Scatterv` domina el tiempo y el speedup puede ser < 1. Esto es coherente con Amdahl: la fracci?n de comunicaci?n/secuencial limita la ganancia.")
    add_table(doc, [
        ["Muestras", "Secuencial", "OpenMP 2", "OpenMP 4", "MPI", "H?brido"],
        ["4,000", "0.425 ms", "0.244 ms", "0.188 ms", "0.771 ms", "1.290 ms"],
        ["20,000", "2.367 ms", "1.277 ms", "0.925 ms", "5.841 ms", "6.559 ms"],
        ["100,000", "12.229 ms", "6.750 ms", "4.854 ms", "18.930 ms", "16.615 ms"],
        ["250,000", "29.829 ms", "16.902 ms", "34.063 ms", "32.997 ms", "40.467 ms"],
    ], "Tabla 5. Medianas Hito 2. Fuente: results/benchmark_global.csv.")

    doc.add_heading("5.3 Evaluaci?n del pipeline con las 76 fotos nuevas", 2)
    p(doc, "Las 76 fotograf?as aportadas por el usuario se separaron en train/valid/test/excluded. Las 15 de prueba no se usaron para entrenar. El detector v2 se reentren? con hojas a encuadre completo para corregir el rechazo `detector_no_leaf`.")
    add_table(doc, [
        ["M?trica", "Antes", "Despu?s"],
        ["Hojas reservadas detectadas (score >= 0.25)", "11/15", "15/15"],
        ["Diagn?stico correcto en reservadas", "5/15", "10/15"],
        ["Abstenciones en reservadas", "6/15", "3/15"],
        ["Incorrectas en reservadas", "4/15", "2/15"],
        ["Mancha gris hist?rica PlantVillage", "15/48", "46/48"],
        ["Falsos diagn?sticos en 25 especies PlantDoc", "0/25", "0/25"],
    ], "Tabla 6. Evaluaci?n del detector v2 y pipeline. Fuente: docs/pipeline/nuevas-hojas-76.md y results/leaf_detector/new76_v2/evaluation.json.")

    doc.add_heading("5.4 Discusi?n: Amdahl, Gustafson y cuellos de botella", 2)
    p(doc, "Ley de Amdahl: al fijar el tama?o del problema, la parte secuencial/comunicaci?n limita el speedup. Se observa en el Hito 2 sint?tico, donde MPI empeora por overhead de `Scatterv/Gatherv`. Ley de Gustafson: al aumentar el trabajo ?til por proceso, la paralelizaci?n puede justificar su costo; esto se observa mejor en Fase 25, donde el volumen de inferencia real hace rentable MPI.")
    p(doc, "Cuellos de botella identificados: carga/decodificaci?n de imagen y overhead HTTP; transferencia de tensores y sincronizaci?n MPI; memoria RAM limitada en contenedores; variabilidad t?rmica del host; y calidad de entrada (desenfoque, encuadre, hoja no completa). El pipeline persistente mitiga el costo de recargar modelos; la cola acotada evita acumulaci?n infinita de fotogramas.")


def section_conclusiones(doc):
    doc.add_heading("6. Conclusiones e impacto social/productivo", 1)
    bullet(doc, "Se construy? un cl?ster contenerizado reproducible con Docker Compose, 3 nodos y OpenMPI, cumpliendo la arquitectura de laboratorio exigida por la gu?a.")
    bullet(doc, "Se implementaron y evaluaron modalidades secuencial, OpenMP, MPI e h?brida en el contexto del proyecto; los resultados muestran que el paralelismo es ?til cuando el c?mputo por mensaje es suficiente para amortizar la comunicaci?n.")
    bullet(doc, "El pipeline de c?mara separa detecci?n, verificaci?n y clasificaci?n, reduciendo falsos positivos y permitiendo respuesta en vivo con la interfaz React.")
    bullet(doc, "La adaptaci?n con las 76 fotos nuevas mejor? la detecci?n de hojas del usuario (15/15 reservadas detectadas) y mantuvo 0 falsos diagn?sticos en 25 especies no ma?z del control.")
    bullet(doc, "El sistema es un piloto acad?mico: no reemplaza diagn?stico agron?mico, requiere validaci?n de campo, y sus m?tricas de rendimiento se obtuvieron en contenedores sobre un mismo host.")
    p(doc, "Impacto social/productivo: la propuesta apunta a apoyar la detecci?n temprana de enfermedades foliares en ma?z, un cultivo relevante para la regi?n del Gran Chaco. Un despliegue futuro podr?a integrarse con asistencia t?cnica agr?cola, registros de parcela y validaci?n por especialistas.")


def section_repro(doc):
    doc.add_heading("7. Reproducibilidad y repositorio", 1)
    p(doc, "El repositorio contiene c?digo fuente, scripts, documentaci?n, Dockerfile/compose y artefactos de resultados. La estructura relevante es:")
    code_block(doc, [
        "vision_artificial_proyect/",
        "  compose.yaml                 # cl?ster Docker: master, worker1, worker2",
        "  infrastructure/docker/       # Dockerfile y configuraci?n de nodos",
        "  src/                         # C++: backend, pipeline MPI, gates, inferencia",
        "  web/                         # React + Vite: interfaz de c?mara y an?lisis",
        "  scripts/                     # benchmark, dataset, docs, backend",
        "  docs/                        # documentaci?n t?cnica y gu?as",
        "  results/                     # m?tricas, evaluaciones, manifests",
        "  data/nuevas_hojas/           # 76 fotograf?as aportadas por usuario",
    ])
    p(doc, "Comandos m?nimos de reproducci?n:")
    code_block(doc, [
        "docker compose up -d --build",
        "docker compose exec -u mpiuser master bash /workspace/maizvision/scripts/backend/run_new76.sh",
        "npm --prefix web install",
        "npm --prefix web run dev -- --mode pilot",
        "# Generar informe:",
        ".\\.venv\\Scripts\\python.exe -B scripts/docs/build_docx.py",
    ])
    p(doc, "Para detener: `docker compose exec -T master pkill -TERM -x mpirun` y luego `docker compose stop`. No usar `docker compose down -v` porque elimina el volumen con modelos.")


def section_referencias(doc):
    doc.add_heading("8. Referencias bibliogr?ficas", 1)
    refs = [
        "Message Passing Interface Forum. *MPI: A Message-Passing Interface Standard*, Version 4.1, 2023.",
        "OpenMP Architecture Review Board. *OpenMP Application Programming Interface*, Version 5.2, 2021.",
        "Docker Inc. *Docker Compose Specification*. https://docs.docker.com/compose/",
        "ONNX Runtime Developers. *ONNX Runtime Documentation*. https://onnxruntime.ai/",
        "Ultralytics. *YOLO11 Documentation*. https://docs.ultralytics.com/",
        "Howard, A. et al. \"Searching for MobileNetV3\". *ICCV*, 2019.",
        "Amdahl, G. M. \"Validity of the single processor approach to achieving large scale computing capabilities\". *AFIPS*, 1967.",
        "Gustafson, J. L. \"Reevaluating Amdahl's Law\". *Communications of the ACM*, 31(5), 1988.",
        "PlantVillage Dataset. Hughes, D. P.; Salath?, M. \"An open access repository of images on plant health\". 2015.",
        "Repositorio del proyecto Ma?zVision: https://github.com/BrayanIribe/vision_artificial_proyect",
    ]
    for i, r in enumerate(refs, 1):
        para = doc.add_paragraph()
        para.paragraph_format.space_after = Pt(3)
        para.paragraph_format.left_indent = Cm(0.5)
        para.paragraph_format.first_line_indent = Cm(-0.5)
        set_font(para.add_run(f"[{i}] "), size=11)
        add_md_runs(para, r)


def main():
    doc = Document()
    style_setup(doc)
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.5)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.footer.is_linked_to_previous = False
    footer_para = section.footer.paragraphs[0]
    footer_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(footer_para.add_run("Ma?zVision - TEL420 Sistemas Paralelos - P?gina "), size=9, color=GRAY)
    page_number(footer_para)

    cover(doc)
    abstract_section(doc)
    doc.add_page_break()
    doc.add_heading("?ndice", 1)
    add_toc(doc)
    doc.add_page_break()
    section_intro(doc)
    section_marco(doc)
    doc.add_page_break()
    section_arquitectura(doc)
    section_implementacion(doc)
    doc.add_page_break()
    section_resultados(doc)
    doc.add_page_break()
    section_conclusiones(doc)
    section_repro(doc)
    doc.add_page_break()
    section_referencias(doc)

    doc.core_properties.title = "Ma?zVision - Informe T?cnico Integrador"
    doc.core_properties.author = "Equipo Ma?zVision"
    doc.core_properties.comments = "Generado por scripts/docs/build_docx.py"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"OK: {OUT} ({OUT.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
