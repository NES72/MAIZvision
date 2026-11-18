

export interface DiseaseInfo {
  id: number;
  name: string;
  label: string;
  description: string;
  symptoms: string[];
  causes: string;
  conditions: string;
  prevention: string[];
  management: string[];
  treatment: string;
  warning: string;
  sources: string[];
}

export const DISEASE_KNOWLEDGE: DiseaseInfo[] = [
  {
    id: 0,
    name: "Common rust",
    label: "Roya común",
    description:
      "La roya común es una enfermedad fúngica causada por Puccinia sorghi. Produce pústulas de color marrón-rojizo en ambas superficies de la hoja. Es una de las enfermedades más frecuentes del maíz en regiones tropicales y subtropicales.",
    symptoms: [
      "Pústulas pequeñas, redondas u ovaladas, de color marrón a rojizo, en ambas caras de la hoja.",
      "Las pústulas pueden fusionarse en manchas alargadas de color marrón.",
      "En infecciones severas, las hojas se secan prematuramente.",
      "El hongo produce esporas que se dispersan por el viento.",
    ],
    causes: "Hongo Puccinia sorghi. Se propaga por esporas transportadas por el viento desde zonas infectadas.",
    conditions:
      "Temperaturas moderadas (16-25 °C), alta humedad relativa (>90%), rocío prolongado. Favorecida por lluvias frecuentes.",
    prevention: [
      "Usar variedades resistentes o tolerantes.",
      "Rotar cultivos para reducir el inóculo.",
      "Eliminar restos de cultivo infectados.",
      "Sembrar en fechas que eviten los picos de esporas.",
    ],
    management: [
      "Monitorear el cultivo regularmente durante el desarrollo vegetativo.",
      "Eliminar plantas muy infectadas para reducir la fuente de inóculo.",
      "Mantener una nutrición balanceada para fortalecer las plantas.",
    ],
    treatment:
      "Fungicidas a base de triazoles (tebuconazol) o estrobilurinas (azoxistrobina) pueden ser efectivos si se aplican al inicio de la infección. Consultar el registro y la etiqueta del producto antes de aplicar. Usar equipo de protección personal. Respetar el período de carencia.",
    warning:
      "Las recomendaciones son orientativas. El diagnóstico debe confirmarse con un técnico agrícola. La confianza del modelo no equivale a certeza fitopatológica.",
    sources: [
      "CIMMYT — Maize Diseases: A Guide for Field Identification",
      "FAO — Integrated Pest Management for Maize",
    ],
  },
  {
    id: 1,
    name: "Gray leaf spot",
    label: "Mancha gris de la hoja",
    description:
      "La mancha gris de la hoja es causada por el hongo Cercospora zeae-maydis. Produce lesiones rectangulares de color gris a marrón que siguen las nervaduras de la hoja. Es una enfermedad importante en regiones cálidas y húmedas.",
    symptoms: [
      "Lesiones rectangulares, de color gris claro a marrón, delimitadas por las nervaduras.",
      "Las lesiones se alargan y pueden cubrir gran parte de la hoja.",
      "En infecciones avanzadas, las hojas se secan desde la punta.",
      "Las lesiones tienen bordes bien definidos.",
    ],
    causes: "Hongo Cercospora zeae-maydis. Sobrevive en restos de cultivo y se dispersa por esporas.",
    conditions:
      "Temperaturas cálidas (25-30 °C), alta humedad, rocío prolongado, lluvias frecuentes. Favorecida por monocultivo y alta densidad de siembra.",
    prevention: [
      "Rotación de cultivos (evitar maíz consecutivo).",
      "Uso de variedades resistentes.",
      "Manejo de residuos de cultivo (entierro o compostaje).",
      "Evitar siembras tardías en zonas de alto riesgo.",
    ],
    management: [
      "Monitorear el cultivo desde el estado V6.",
      "Mantener espaciamiento adecuado para ventilación.",
      "Fertilización balanceada para evitar estrés.",
    ],
    treatment:
      "Fungicidas a base de estrobilurinas o triazoles pueden ser efectivos. Aplicar al primer signo de infección. Consultar el registro y la etiqueta del producto. Usar equipo de protección personal.",
    warning:
      "Las recomendaciones son orientativas. El diagnóstico debe confirmarse con un técnico agrícola. La confianza del modelo no equivale a certeza fitopatológica.",
    sources: [
      "CIMMYT — Maize Diseases: A Guide for Field Identification",
      "University of Illinois Extension — Gray Leaf Spot of Corn",
    ],
  },
  {
    id: 2,
    name: "Healthy",
    label: "Hoja sana",
    description:
      "La hoja no presenta síntomas visibles de enfermedad. El color, la textura y la estructura son normales para una planta de maíz en buen estado.",
    symptoms: [
      "Color verde uniforme sin manchas ni pústulas.",
      "Textura lisa y sin lesiones.",
      "Sin deformaciones ni decoloración.",
    ],
    causes: "No aplica — la hoja está sana.",
    conditions: "Condiciones de cultivo adecuadas: riego, nutrición y manejo fitosanitario correctos.",
    prevention: [
      "Mantener buenas prácticas de cultivo.",
      "Rotación de cultivos.",
      "Monitoreo regular para detectar problemas temprano.",
      "Uso de semilla certificada.",
    ],
    management: [
      "Continuar con el manejo actual del cultivo.",
      "Mantener la fertilización y el riego adecuados.",
      "Realizar monitoreo periódico.",
    ],
    treatment:
      "No se requiere tratamiento. Continuar con las buenas prácticas agrícolas y el monitoreo preventivo.",
    warning:
      "La confianza del modelo no equivale a certeza fitopatológica. Si se observan síntomas no detectados por el modelo, consultar a un técnico.",
    sources: [
      "CIMMYT — Good Agricultural Practices for Maize",
    ],
  },
  {
    id: 3,
    name: "Leaf blight",
    label: "Tizón foliar",
    description:
      "El tizón foliar (principalmente Helminthosporium turcicum / Exserohilum turcicum) produce lesiones alargadas de color marrón a gris en las hojas. Puede causar pérdidas significativas en variedades susceptibles.",
    symptoms: [
      "Lesiones alargadas, de color marrón a gris, con forma de huso o elipse.",
      "Las lesiones siguen las nervaduras de la hoja.",
      "En infecciones severas, las hojas se secan completamente.",
      "Puede haber signos de esporulación (polvo oscuro) en las lesiones.",
    ],
    causes: "Hongo Exserohilum turcicum (sinónimo Helminthosporium turcicum). Sobrevive en restos de cultivo.",
    conditions:
      "Temperaturas moderadas a cálidas (18-27 °C), alta humedad, rocío prolongado. Favorecido por monocultivo y siembras tardías.",
    prevention: [
      "Usar variedades resistentes.",
      "Rotación de cultivos.",
      "Manejo de residuos de cultivo.",
      "Evitar siembras tardías.",
    ],
    management: [
      "Monitorear desde el estado V8.",
      "Eliminar plantas muy infectadas.",
      "Mantener nutrición balanceada.",
    ],
    treatment:
      "Fungicidas a base de triazoles o estrobilurinas pueden ser efectivos. Aplicar preventivamente o al primer síntoma. Consultar registro y etiqueta del producto.",
    warning:
      "Las recomendaciones son orientativas. El diagnóstico debe confirmarse con un técnico agrícola. La confianza del modelo no equivale a certeza fitopatológica.",
    sources: [
      "CIMMYT — Maize Diseases: A Guide for Field Identification",
      "Purdue University Extension — Northern Corn Leaf Blight",
    ],
  },
  {
    id: 4,
    name: "Maize streak virus",
    label: "Virus del rayado del maíz",
    description:
      "El virus del rayado del maíz (MSV) es causado por un geminivirus transmitido por chicharritas (Cicadulina spp.). Produce rayas amarillas o blancas a lo largo de las hojas. No tiene tratamiento químico directo.",
    symptoms: [
      "Rayas amarillas o blancas a lo largo de las hojas, paralelas a las nervaduras.",
      "Las rayas pueden ser continuas o discontinuas.",
      "En plantas jóvenes, las rayas son más evidentes.",
      "Puede haber enanismo y reducción del rendimiento.",
    ],
    causes:
      "Geminivirus (MSV) transmitido por chicharritas (Cicadulina spp.). No se transmite por semilla.",
    conditions:
      "Presencia del vector (chicharritas). Favorecido por altas temperaturas y sequía. Las chicharritas se reproducen en pastos y malezas.",
    prevention: [
      "Usar variedades resistentes o tolerantes.",
      "Control de malezas que hospedan chicharritas.",
      "Sembrar en fechas que eviten los picos del vector.",
      "Control químico del vector cuando sea necesario.",
    ],
    management: [
      "Monitorear la presencia de chicharritas.",
      "Eliminar plantas infectadas para reducir la fuente de inóculo.",
      "Mantener el campo libre de malezas.",
    ],
    treatment:
      "No existe tratamiento químico para el virus. El manejo se basa en el control del vector (chicharritas) con insecticidas registrados, variedades resistentes y prácticas culturales. Consultar a un técnico agrícola.",
    warning:
      "Las recomendaciones son orientativas. El diagnóstico debe confirmarse con un técnico agrícola. La confianza del modelo no equivale a certeza fitopatológica. No se recomiendan fungicidas para esta enfermedad viral.",
    sources: [
      "CIMMYT — Maize Streak Virus",
      "FAO — Maize Diseases",
      "SENASAG Bolivia — Enfermedades del Maíz",
    ],
  },
];
