"""The help page of the desktop app, in Arabic and English.

page(language, mono) gives the whole page as rich text for the app, and
markdown() the English page for docs/HELP.md:

    python guide.py > docs/HELP.md

Every piece of text is an (Arabic, English) pair, and every equation is written
once and shown as it is in both languages. The measured figures are the ones
the README reports.
"""
import html
import re

LRE, PDF = "‪", "‬"  # keep an equation left-to-right inside right-to-left text


# Inside Arabic text: a function such as x(t), or a number or Latin word with what joins it
# to the next one ("e = 0.78", "H.264").
LATIN = re.compile(r"[A-Za-z_]+\([A-Za-z0-9, ]*\)|[0-9A-Za-zα-ωΑ-Ω][0-9A-Za-zα-ωΑ-Ω .=+\-−%°×·/²]*[0-9A-Za-zα-ωΑ-Ω%°²]|[0-9A-Za-z]")
OPEN, CLOSE = "\x01", "\x02"  # stand in for the tags until the text has been escaped


def _upright(text):
    """Arabic text as rich text, its numbers and Latin words kept left-to-right and
    in the Latin font. Left to the Arabic font, digits come out taller than the
    line and push the lines of a paragraph apart."""
    marked = html.escape(LATIN.sub(lambda m: OPEN + m.group(0) + CLOSE, text))
    return marked.replace(OPEN, f"<span style=\"font-family:'Helvetica Neue', Arial, sans-serif\">{LRE}").replace(CLOSE, f"{PDF}</span>")


# ---- 1. how the system works

STEPS = [
    ("حركة الكاميرا", "The camera's movement",
     "تُتابَع رقع ثابتة من الإطار الأول في كل إطار. الإزاحة والتقريب اللذان تتفق عليهما أغلب الرقع هما حركة الكاميرا، فتُخرَج من الإطارات قبل أي تحليل.",
     "Patches of the first frame are looked for in every frame. The shift and zoom most of them agree on are the camera's movement; it is taken out of the frames before anything else."),
    ("البحث عن منطقة تتحرك", "Looking for an area that moves",
     "منطقة صغيرة (16×16 بكسل) تُبحَث عنها في الإطار التالي بمطابقة القوالب. إن وُجدت في مكان آخر فهي تتحرك.",
     "A small area (16×16 px) is looked for in the next frame by template matching. Found somewhere else, it is moving."),
    ("تنمية المنطقة", "Growing the area",
     "تُوسَّع المنطقة من كل جهة ما دام الجزء المضاف يتحرك معها بالإزاحة نفسها. تقف الجهة حين يرتفع الفرق أو تبلغ حافة الإطار.",
     "The area is widened on every side while the added strip moves with it by the same shift. A side stops when the difference rises or it reaches the frame's edge."),
    ("المتابعة عبر الزمن", "Following it through time",
     "تُتابَع المنطقة إطارًا بإطار إلى الأمام وإلى الخلف. إن ضاعت داخل الصورة تُعاد المتابعة مع السماح لها بأن تدور وتكبر.",
     "The area is followed frame by frame, forward and backward. If it is lost inside the picture, it is followed again allowing it to turn and to change size."),
    ("من المواضع إلى معادلات", "From places to equations",
     "مواضع المنطقة عبر الزمن تُحوَّل إلى معادلة في الزمن. يُبقى الخط المستقيم ما لم يشرح منحنى القياسات بوضوح أفضل. إن لم تكفِ معادلة واحدة جُرّبت معادلة دورية، وإلا قُسم المسار زمنيًا عند أشد انعطاف فيه.",
     "The area's places over time become an equation of time. A straight line is kept unless a curve explains the measurements clearly better. If one equation is not enough, a periodic one is tried; failing that, the path is cut in time at its sharpest turn."),
    ("القوانين والأحداث", "Laws and events",
     "تُسمّى كل معادلة باسم قانونها (سرعة ثابتة، سقوط حر، احتكاك، حركة دورية). وكل تغيّر مفاجئ في السرعة بين معادلتين يُفسَّر حدثًا: ارتدادًا عن سطح، أو تصادمًا بين جسمين.",
     "Each equation is given the name of its law (steady speed, free fall, friction, periodic motion). Every sudden change of velocity between two equations is explained as an event: a bounce off a surface, or a hit between two objects."),
    ("الخلفية والقصاصات", "Background and cut-outs",
     "الخلفية هي الإطار الأول بعد إزالة الأجسام منه (ما تحتها يؤخذ من إطار لاحق انكشف فيه). ولكل جسم قصاصة واحدة بحدوده.",
     "The background is the first frame with the objects removed (what they hide is taken from a later frame where it shows). Each object gets one cut-out with its outline."),
    ("سطوع الصورة كلها", "Brightness of the whole picture",
     "يُقارَن كل إطار بما تتوقعه الحركة وحدها، ويُحسب لكل لون معامل وإزاحة يفسّران الفرق في الصورة كلها.",
     "Each frame is compared with what motion alone predicts; one gain and one offset per colour explain the difference over the whole picture."),
    ("الإضاءة والظل الموضعيان", "Local light and shadow",
     "ما بقي بلا تفسير ولم يتحرك هو تغيّر لوني: يُحاط بمنحنى مغلق متعدد النقاط، ويُتابَع توسّعه، ويُقاس تدرّج اللون عبر حافته.",
     "What is still unexplained and did not move is a change of colour: it is outlined with a closed multi-point curve, its spreading is followed, and the colour gradient across its edge is measured."),
    ("إعادة البناء", "Rebuilding",
     "أي إطار، عند أي زمن t ولو كسريًّا أو بعد نهاية المقطع، يُبنى بالترتيب: الخلفية، ثم كل جسم حيث تضعه معادلته، ثم الإضاءة الموضعية، ثم سطوع الصورة، ثم حركة الكاميرا.",
     "Any frame, at any time t, fractional or past the end of the clip, is built in this order: the background, then each object where its equation puts it, then the local light, then the picture's brightness, then the camera's movement."),
]

# ---- 2. the motions and their equations

MOTIONS = [
    (("سرعة ثابتة", "Steady speed"), "x(t) = x0 + v·(t − t0)",
     ("جسم لا تؤثر فيه قوة: كرة على طاولة قبل أن تتباطأ.", "An object no force acts on: a ball on a table before it slows."),
     ("كرة وظل: 4.400 بكسل/إطار، والحقيقة 4.4", "Ball and shadow: 4.400 px/frame, truth 4.4")),
    (("قوة ثابتة: سقوط حر أو احتكاك", "Constant force: free fall or friction"), "x(t) = x0 + v·(t − t0)\n  + ½·a·(t − t0)²",
     ("تسارع ثابت a. إن اتجه إلى الأسفل وتكرر في أكثر من مقطع فهو جاذبية. إن عاكس الحركة فهو احتكاك.", "A constant acceleration a. Pointing down and shared by several stretches, it is gravity. Pointing against the motion, it is friction."),
     ("كرة تسقط: 0.347 بكسل/إطار²، والحقيقة 0.35", "Falling ball: 0.347 px/frame², truth 0.35")),
    (("تغيّر أسّي: مقاومة تتناسب مع السرعة", "Exponential change: drag in proportion to speed"), "x(t) = c + A·exp(k·(t − t0))",
     ("حركة تخمد نحو السكون (k سالب)، أو توسّع يتباطأ.", "A motion dying away towards rest (k negative), or a spreading that slows."),
     ("تظهر في مقاطع من البلياردو", "Shows in stretches of the billiards clip")),
    (("حركة دورية", "Periodic motion"), "x(t) = c + Σ A_k·sin(k·ω·(t − t0) + φ_k)\nk = 1, 2, 3",
     ("تأرجح أو اهتزاز. الدورة T = 2π/ω، وهي واحدة للمحورين x و y. المضاعفات (k = 2، 3) تصف شكل التأرجح حين لا يكون جيبًا خالصًا. تُقبل إذا غطّى المقطع دورة ونصفًا على الأقل.", "A swing or a vibration. The cycle is T = 2π/ω, one for both x and y. The multiples (k = 2, 3) describe the shape of a swing that is not a pure sine. It is accepted when the clip covers at least a cycle and a half."),
     ("بندول: دورة 60.0 إطارًا، والحقيقة 60", "Pendulum: cycle of 60.0 frames, truth 60")),
    (("دوران", "Turning"), "turn(t) = θ0 + ω·(t − t0)",
     ("زاوية الجسم بالدرجات منذ الإطار الذي وُجد فيه. ومعها نقطة الدوران: النقطة التي لا يتأرجح مسارها مع كل لفّة.", "The object's angle in degrees since the frame it was found in. With it comes the pivot: the point whose own path does not wobble with each turn."),
     ("مربع يدور: 2.499°/إطار، والحقيقة 2.5", "Turning square: 2.499°/frame, truth 2.5")),
    (("تغيّر الحجم", "Change of size"), "size(t) = 1 + g·(t − t0)",
     ("جسم يقترب من الكاميرا أو يبتعد عنها. القيمة 1 هي حجمه في الإطار الذي وُجد فيه.", "An object coming towards the camera or going away from it. 1 = its size in the frame it was found in."),
     ("مربع يكبر: 0.40% في الإطار، والحقيقة 0.40%", "Growing square: 0.40% a frame, truth 0.40%")),
    (("ارتداد عن سطح", "Bounce off a surface"), "v⊥ after = −e·v⊥ before",
     ("حدث بين معادلتين. e نسبة ما يبقى من السرعة العمودية على السطح. اتجاه السطح يؤخذ من اتجاه تغيّر السرعة، ولحظة الارتداد هي لحظة تلاقي المعادلتين، بين إطارين.", "An event between two equations. e is the share of the speed into the surface that is kept. The surface's direction comes from the direction of the change of velocity, and the moment is where the two equations meet, between two frames."),
     ("كرة ترتد: e = 0.78، والحقيقة 0.78. اللحظات 36.8 و94.0 و138.7، والحقيقة 36.7 و94.0 و138.7", "Bouncing ball: e = 0.78, truth 0.78. Moments 36.8, 94.0, 138.7; truth 36.7, 94.0, 138.7")),
    (("تصادم جسمين", "Two objects colliding"), "m1·Δv1 = −m2·Δv2\ne = parting speed / closing speed",
     ("جسمان تتغيّر سرعتاهما في اللحظة نفسها وهما متلامسان، والتغيّران متعاكسان. منه تُحسب نسبة الكتلتين ونسبة ما بقي من سرعة التقارب.", "Two objects whose velocities change at the same moment while touching, the two changes pointing opposite ways. It gives the ratio of the masses and the share of the closing speed that is kept."),
     ("كرة تصدم كرة: e = 0.90 والحقيقة 0.90، نسبة الكتلتين 1.00 والحقيقة 1", "Ball hitting a ball: e = 0.90, truth 0.90; mass ratio 1.00, truth 1")),
    (("حركة الكاميرا", "The camera's movement"), "dx(t), dy(t), zoom(t)\np′ = zoom·(p − c) + c + (dx, dy)",
     ("تحريك وتقريب حول وسط الصورة c. إن اتبعت الحركة معادلات حُفظت معادلات، وإن كانت اهتزازًا حُفظت إزاحة لكل إطار.", "A pan and a zoom about the middle of the picture c. A movement that follows equations is kept as equations; a sway is kept as one shift per frame."),
     ("كاميرا مولَّدة: 0.100 و−0.040 بكسل/إطار وتقريب 0.030%، وهي القيم الحقيقية", "Generated camera: 0.100 and −0.040 px/frame and a zoom of 0.030%, the true values")),
    (("سكون، دخول، خروج", "Rest, entering, leaving"), "t_first ≤ t ≤ t_last",
     ("لكل جسم حدود زمنية: متى يظهر ومتى يختفي، وهل يقف قبل الحركة أو بعدها. السكون لا يُفرَض عليه معادلة.", "Each object has bounds in time: when it appears and when it goes, and whether it stands still before or after moving. Rest is not forced into an equation."),
     ("", "")),
    (("ساعة خاصة للجسم (للتحرير)", "An object's own clock (for editing)"), "t′ = t0 + rate·(t − t0)",
     ("رقم واحد يجعل جسمًا واحدًا أسرع أو أبطأ على مساره نفسه، والباقي كما هو.", "One number makes one object faster or slower along its own path, the rest untouched."),
     ("بلياردو: الكرة البيضاء بنصف سرعتها", "Billiards: the white ball at half its speed")),
]

# ---- 3. colour

COLOUR = [
    (("سطوع الصورة كلها", "Brightness of the whole picture"), "frame_c(t) = gain_c(t)·scene_c + offset_c(t)\nc ∈ {R, G, B}",
     ("تعريض الكاميرا وإضاءة المكان ينجرفان قليلًا. لكل إطار ولكل لون معامل وإزاحة، يُحسبان من البكسلات التي تتبع البقية فقط، فلا يشدّهما ظل موضعي أو جسم تحرك. هذه سلسلة أرقام لكل إطار، لا معادلة بعد.",
      "The camera's exposure and the room's light drift a little. Each frame and each colour gets a gain and an offset, worked out from the pixels that follow the rest only, so a local shadow or a moved object does not pull them. This is a series of numbers per frame, not yet an equation.")),
    (("شكل الظل أو الضوء", "The shape of the shadow or light"), "outline(t) = centre(t)\n  + shape·(width(t)/2, height(t)/2)",
     ("منحنى مغلق متعدد النقاط يُحفظ مرة واحدة بشكل نسبي، ثم أربع معادلات في الزمن تحرّكه وتوسّعه: العرض، الارتفاع، ومركزه cx و cy.",
      "A closed multi-point curve is kept once in relative form; four equations of time then move and spread it: width, height, and its centre cx and cy.")),
    (("تدرّج اللون عبر الحافة", "The colour gradient across the edge"), "pixel′_c = pixel_c · gain_c(d)",
     ("d بُعد البكسل عن الحافة (موجب في الداخل). لكل لون منحنى معامل خاص، فيخرج الظل بحافة ناعمة وبميل لوني: في مقطع الكرة والظل المعاملات في الداخل أحمر 0.50، أخضر 0.56، أزرق 0.62، أي ظل يميل إلى الزرقة.",
      "d is the pixel's distance from the edge (positive inside). Each colour has its own gain curve, so the shadow comes out with a soft edge and a tint: in the ball-and-shadow clip the gains inside are red 0.50, green 0.56, blue 0.62, a shadow leaning blue.")),
    (("كيف يُفرَّق الظل عن جسم", "Telling a shadow from an object"), "",
     ("تغيّر الإضاءة يُبقي نقش السطح تحته ويغيّر سطوعه فقط. الجسم يستبدل النقش. لذلك يحتاج الكشف إلى سطح له نقش، وإلى تغيّر يتجاوز 8%.",
      "A change of light keeps the texture of the surface underneath and only changes its brightness. An object replaces the texture. So finding it needs a textured surface and a change above 8%.")),
]

# ---- 4. applications

APPLICATIONS = [
    (("قياس السرعة والكبح", "Measuring speed and braking"), ("قياس السرعة", "Measure the speed"),
     ("فيديو فيه جسم صلب يُعرَف طول فيه ومعدل الإطارات: اختبارات تصادم، تحليل حوادث، رياضة، تجارب فيزياء.", "Video of a rigid object with one known length and a known frame rate: crash tests, accident analysis, sport, physics experiments."),
     ("شاحنة NHTSA: 56.8 كم/ساعة، والسرعة المقرَّرة 56.3 (+0.9%). الكبح من 51 إلى 11 كم/ساعة في 67 مللي ثانية، أي 17 ضعف الجاذبية.", "NHTSA truck: 56.8 km/h, the test's set speed is 56.3 (+0.9%). Braking from 51 to 11 km/h in 67 ms, that is 17 g."),
     ("ينجح. طول واحد وزمن الإطار يأتيان من خارج الصورة.", "Works. One length and the frame time come from outside the picture.")),
    (("المقياس من الجاذبية", "Scale from gravity"), ("المقياس من الجاذبية", "Scale from gravity"),
     ("أي مشهد فيه سقوط حر في مستوى عمودي على اتجاه الكاميرا، ولا يُعرف فيه أي طول.", "Any scene with a free fall in a plane square to the camera's view, where no length is known."),
     ("كرة مولَّدة: التسارع 0.347 بكسل/إطار² يساوي 9.81 م/ث²، إذن البكسل 31.4 مم.", "Generated ball: 0.347 px/frame² equals 9.81 m/s², so one pixel is 31.4 mm."),
     ("مبدأ مُثبَت على فيديو مولَّد فقط.", "A principle shown on a generated clip only.")),
    (("التنبؤ بالاصطدام", "Forecasting an impact"), ("التنبؤ بالاصطدام", "Forecast the impact"),
     ("جسم يتجه نحو حاجز معروف الموضع: مساعدة السائق، حماية بوابة أو رصيف تحميل.", "An object heading for an obstacle whose place is known: driver assistance, guarding a gate or a loading dock."),
     ("الشاحنة: رأى 26 مللي ثانية وأخطأ لحظة الاصطدام بـ 3.4 مللي ثانية (1.2 إطار).", "The truck: it saw 26 ms and missed the moment of impact by 3.4 ms (1.2 frames)."),
     ("ينجح. موضع الحاجز حُدِّد يدويًا.", "Works. The obstacle's place was given by hand.")),
    (("رأى جزءًا وتوقع الباقي", "See a part, forecast the rest"), ("رأى جزءًا: توقع الباقي", "See a part, forecast the rest"),
     ("حركة لها قانون يتكرر: كرة ترتد، بندول، آلة تدور. يفيد حين تُحجَب الكاميرا أو ينقطع البث.", "Motion with a law that repeats: a bouncing ball, a pendulum, a turning machine. Useful when the camera is blocked or the feed drops."),
     ("كرة ترتد: رأى 80 إطارًا وتوقع 70، منها ارتدادان لم يرهما (توقعهما عند الإطارين 94.0 و138.7، وهما الحقيقيان): 39.5 dB، وبدون قانون الارتداد 31.4، وبتثبيت آخر إطار 26.9. بندول: 39.2 مقابل 27.2. بلياردو حقيقي: 24.0 مقابل 24.1 بدون القانون، أي لا فائدة هناك.", "Bouncing ball: it saw 80 frames and forecast 70, with two bounces it never saw (forecast at frames 94.0 and 138.7, the true ones): 39.5 dB; without the bounce law 31.4; holding the last frame 26.9. Pendulum: 39.2 against 27.2. Real billiards: 24.0 against 24.1 without the law, so no gain there."),
     ("ينجح على المولَّد. على الحقيقي يعرف الارتداد فقط عن سطح رأى شيئًا يرتد عنه.", "Works on generated clips. On real footage it knows a bounce only off a surface it saw something bounce off.")),
    (("حركة بطيئة وإطارات بينية", "Slow motion and in-between frames"), ("حركة بطيئة ×4", "Slow motion ×4"),
     ("حين تُراد سلاسة بلا تشويه في جسم صلب معروف. للفيديو العام، الطرق الموجودة أفضل.", "When smoothness with no warping is wanted for a known rigid object. For general video the existing methods are better."),
     ("بلياردو، بإخفاء إطار من كل اثنين: {between_model} dB، والتدفق البصري {between_flow} dB.", "Billiards, hiding every other frame: {between_model} dB; optical flow {between_flow} dB."),
     ("يخسر أمام التدفق البصري الرخيص.", "Loses to cheap optical flow.")),
    (("تحرير جسم واحد", "Editing one object"), ("أبطئ / ضاعف / احذف الجسم المختار", "Slow / double / remove the chosen object"),
     ("مونتاج وشرح: تغيير توقيت جسم، أو حذفه، والباقي لا يُمَس.", "Editing and explaining: change one object's timing, or remove it, with the rest untouched."),
     ("بلياردو: الكرة البيضاء من 177 إلى 89 بكسل/ثانية، والصفراء بتوقيتها.", "Billiards: the white ball from 177 to 89 px/s, the yellow one keeps its timing."),
     ("يعمل ويُشاهَد، لا قياس. الجسم المعدَّل لا يعرف اصطدامًا جديدًا قد ينتج.", "Works and is seen, not measured. The edited object knows nothing of a new collision that could follow.")),
    (("إزالة الظل", "Removing the shadow"), ("أزل الظل", "Remove the shadow"),
     ("توحيد إضاءة لقطة، أو تجهيزها لتحليل لا يحتمل تغيّر الإضاءة.", "Evening out the light of a shot, or preparing it for an analysis that cannot bear a change of light."),
     ("كرة وظل: يُعاد البناء بدون معادلة الإضاءة.", "Ball and shadow: rebuilt without the lighting equation."),
     ("يعمل على ظاهرة واحدة تتوسع.", "Works on one spreading phenomenon.")),
    (("تثبيت الكاميرا", "Steadying the camera"), ("ثبّت الكاميرا", "Steady the camera"),
     ("كاميرا محمولة أو على حامل يهتز، قبل أي قياس.", "A hand-held camera or one on a shaking stand, before any measuring."),
     ("كاميرا مولَّدة تتحرك وتقرّب: إعادة البناء من 26.6 إلى 38.5 dB بعد نمذجتها. بلياردو: اهتزاز 6 بكسل يُخرَج.", "Generated panning and zooming camera: rebuilding went from 26.6 to 38.5 dB once it was modelled. Billiards: a 6 px sway is taken out."),
     ("حركة صغيرة وبطيئة فقط. الخلفية هي ما رآه الإطار الأول.", "Small, slow movement only. The background is what the first frame saw.")),
    (("كشف الدخيل", "Spotting an intruder"), ("كشف الدخيل", "Spot the intruder"),
     ("كاميرا ثابتة أمام مشهد هادئ: منزل، مخزن، ساحة ليلًا.", "A still camera on a quiet scene: a house, a store room, a yard at night."),
     ("دب أمام منزل: إنذار عند الثانية 3.3، وبلا إنذار في 45 من 45 إطارًا هادئًا قبله.", "A bear in front of a house: alarm at 3.3 s, and no alarm in 45 of 45 quiet frames before it."),
     ("ينجح. تبديل الكاميرا وضع الألوان يطلق إنذارًا كاذبًا.", "Works. The camera switching its colour mode raises a false alarm.")),
    (("تخزين كاميرا المراقبة", "Storage for a watching camera"), ("تخزين كاميرا المراقبة", "Storage for a watching camera"),
     ("أرشفة ساعات طويلة لا يحدث فيها شيء.", "Archiving long hours in which nothing happens."),
     ("وقت الهدوء: 1.3 بايت للإطار، و H.264 يكتب 405. المقطع كله مع الدخيل: 95 كيلوبايت، و H.264 يبلغ الجودة نفسها بنحو 44.", "Quiet time: 1.3 bytes a frame; H.264 writes 405. The whole clip with the intruder: 95 KB; H.264 reaches the same quality with about 44."),
     ("يتقدم في الهدوء فقط، ويخسر حين يتحرك شيء.", "Ahead in quiet time only; loses once something moves.")),
    (("تخزين فيديو عام", "Storing general video"), ("تبويب المقارنة", "The comparison tab"),
     ("غير مناسب.", "Not suited."),
     ("بلياردو: {storage_model} كيلوبايت عند {storage_db} dB، و H.264 نحو {storage_h264} كيلوبايت.", "Billiards: {storage_model} KB at {storage_db} dB; H.264 about {storage_h264} KB."),
     ("يخسر بوضوح.", "Loses clearly.")),
]

# ---- 5. similar ideas that exist

SIMILAR = [
    (("تعويض الحركة بالكتل", "Block motion compensation"), "H.261 (1988) → MPEG-2\n→ H.264/AVC (2003)\n→ HEVC (2013)\n→ VVC (2020), AV1 (2018)",
     ("الإطار يُقسَّم كتلًا (في H.264: من 16×16 حتى 4×4)، ولكل كتلة متجه حركة بدقة ربع بكسل يدل على مكانها في إطار سابق أو لاحق. إطارات I تُحفظ كاملة، و P و B تُبنى من غيرها. ثم يُحفظ الباقي (الفرق) بتحويل شبيه بـ DCT وتكميم وترميز.",
      "The frame is cut into blocks (in H.264: from 16×16 down to 4×4), and each block gets a motion vector, to a quarter of a pixel, pointing at where it is in an earlier or later frame. I frames are kept whole; P and B frames are built from others. The remainder (the residual) is then kept through a DCT-like transform, quantising and entropy coding."),
     ("الفكرة نفسها: لا تخزّن ما يمكن توقعه من الحركة. الفرق: المتجه رقم لكل كتلة في كل إطار، لا معادلة في الزمن. المشفّر لا يعرف ما الجسم ولا ما قانونه، لكنه يحفظ الباقي، فالصورة مضبوطة بالجودة المطلوبة. هنا لا يُحفظ باقٍ، ولذلك يخسر النموذج في التخزين.",
      "The same idea: do not store what motion predicts. The difference: a vector is a number per block per frame, not an equation of time. The encoder does not know what the object is or what law it follows, but it keeps the residual, so the picture is right to the quality asked for. No residual is kept here, which is why the model loses on storage.")),
    (("التنبؤ الموزون", "Weighted prediction"), "H.264/AVC, HEVC",
     ("لكل إطار مرجعي معامل ضرب وإزاحة، ليتابع المشفّر التعتيم والإضاءة المتغيّرة دون إعادة حفظ الصورة.",
      "A multiplier and an offset per reference frame, so the encoder follows fades and changing light without keeping the picture again."),
     ("هو تمامًا «سطوع الصورة كلها» هنا: معامل وإزاحة لكل إطار. لا مقابل فيه لظل موضعي له شكل ومعادلة توسّع.",
      "This is exactly “brightness of the whole picture” here: a gain and an offset per frame. It has no counterpart for a local shadow with a shape and a spreading equation.")),
    (("ترميز بالأجسام، خلفية واحدة، حركة كاميرا عامة", "Object-based coding, one background, global camera motion"), "MPEG-4 Part 2 (1999):\nVOP, sprite coding, GMC",
     ("أقرب قريب للفكرة. المشهد أجسام فيديو بأشكال حرة (VOP). الخلفية تُرسَل مرة واحدة صورةً كبيرة (sprite)، ثم بضعة معاملات تشويه لكل إطار تصف حركة الكاميرا. وتعويض الحركة العام (GMC) دخل مشفّرات DivX و Xvid.",
      "The nearest relative of the idea. The scene is video objects of free shape (VOPs). The background is sent once as a large picture (a sprite), then a few warping parameters per frame describe the camera's movement. Global motion compensation (GMC) made it into the DivX and Xvid encoders."),
     ("هي «خلفية واحدة وقصاصة لكل جسم وحركة كاميرا» نفسها. لم ينتشر الترميز بالأجسام عمليًا، ومن أسباب ذلك صعوبة فصل الأجسام آليًا، وهي أضعف حلقة هنا أيضًا. والفرق الباقي: معاملاته تُرسَل لكل إطار، لا قانونًا في الزمن.",
      "It is the same “one background + a cut-out per object + camera movement”. Object-based coding saw little use in practice, one reason being how hard it is to separate objects automatically, which is the weakest link here too. The remaining difference: its parameters are sent per frame, not as a law of time.")),
    (("حركة غير انتقالية للكتل", "Motion of blocks beyond shifting"), "VVC/H.266: affine motion\nAV1: global and warped motion",
     ("المشفّرات الحديثة تسمح للكتلة بأن تدور وتكبر وتنحرف، لا أن تنتقل فقط.",
      "Recent encoders let a block turn, grow and shear, not only shift."),
     ("يقابل «الدوران وتغيّر الحجم» هنا. وهنا أيضًا: معاملات لكل إطار هناك، ومعادلة turn(t) و size(t) هنا.",
      "The counterpart of “turning and change of size” here. Again: parameters per frame there, the equations turn(t) and size(t) here.")),
    (("إطار مرجعي طويل الأمد للخلفية", "A long-term reference frame for the background"), "H.264/HEVC long-term\nreference pictures\nsurveillance “smart codecs”",
     ("كاميرات المراقبة تُبقي صورة الخلفية مرجعًا طويلًا وتطيل المسافة بين الإطارات الكاملة حين لا يتحرك شيء.",
      "Surveillance cameras keep a picture of the background as a long reference and stretch the gap between whole frames while nothing moves."),
     ("هو تطبيق «تخزين كاميرا المراقبة». الموجود ناضج ويعمل على كل مشهد. ما يضيفه النموذج هنا أنه يقول لماذا لا يحتاج الإطار إلى بيانات.",
      "This is the “storage for a watching camera” application. What exists is mature and works on every scene. What the model adds is saying why a frame needs no data.")),
    (("تمثيل الفيديو بطبقات", "Video as layers"), "Wang & Adelson, 1994",
     ("بحث يفصل الفيديو إلى طبقات، لكل طبقة صورة وخريطة شفافية وحركة أفينية.",
      "Research that splits a video into layers, each with a picture, a transparency map and an affine motion."),
     ("البنية نفسها تقريبًا. هنا تُضاف معادلة في الزمن وقانون وأحداث فوق الطبقات.",
      "Nearly the same structure. An equation of time, a law and events are added on top of the layers here.")),
    (("التدفق البصري", "Optical flow"), "Horn–Schunck, Lucas–Kanade (1981)\nFarnebäck (2003)",
     ("متجه حركة لكل بكسل بين إطارين. أساس الحركة البطيئة وتثبيت الصورة.",
      "A motion vector for every pixel between two frames. The basis of slow motion and of stabilising."),
     ("أدق في البكسلات وأرخص، ولذلك يتقدم في الإطارات البينية. لكنه حقل أرقام بين إطارين، لا يقول «هذه كرة سرعتها كذا وسترتد».",
      "More exact in pixels and cheaper, which is why it wins on in-between frames. But it is a field of numbers between two frames; it does not say “this is a ball at this speed and it will bounce”.")),
    (("طرح الخلفية", "Background subtraction"), "MOG2 (Zivkovic, 2004)",
     ("نموذج إحصائي لكل بكسل من الخلفية، وما يخالفه حركة. شائع في أنظمة المراقبة.",
      "A statistical model of each background pixel; whatever departs from it is motion. Common in surveillance systems."),
     ("هو أساس «كشف الدخيل». هنا يُضاف تفسير تغيّر السطوع قبل الإنذار، ومعادلة لمسار الدخيل.",
      "The basis of “spotting an intruder”. Explaining a change of brightness before raising the alarm, and an equation for the intruder's path, are added here.")),
    (("التتبع بنموذج حركة", "Tracking with a motion model"), "Kalman filter (1960)\ntime-to-collision in cars\nHawk-Eye",
     ("يُفترض للجسم نموذج (سرعة ثابتة أو تسارع ثابت) ويُحدَّث مع كل قياس. به يُحسب زمن الاصطدام في السيارات، ومسار الكرة في التنس والكريكيت من عدة كاميرات.",
      "A model is assumed for the object (steady speed or steady acceleration) and updated with every measurement. It gives time-to-collision in cars, and the ball's path in tennis and cricket from several cameras."),
     ("هو «التنبؤ بالاصطدام» و«توقع الباقي» في صورة ناضجة. الفرق: هناك النموذج يُختار سلفًا، وهنا يُستخرج شكله من الفيديو.",
      "This is “forecasting an impact” and “forecasting the rest” in a mature form. The difference: there the model is chosen beforehand; here its form is taken from the video.")),
    (("قياس الفيزياء من الفيديو", "Measuring physics from video"), "Tracker (Open Source Physics)\nKinovea",
     ("برامج تعليمية ورياضية: يُعلَّم الجسم في الإطارات (يدويًا أو آليًا) ثم تُطابَق معادلة على موضعه.",
      "Teaching and sports tools: the object is marked in the frames (by hand or automatically), then an equation is fitted to its place."),
     ("هو «القياس من الفيديو». الفرق هنا أن إيجاد الجسم وتقسيم المسار واختيار القانون آلية.",
      "This is “measuring from video”. The difference here is that finding the object, cutting the path and choosing the law are automatic.")),
    (("الفيديو دالةً في الزمن، بشبكة عصبية", "Video as a function of time, by a neural network"), "NeRV (2021)\nlearned video codecs\nRIFE, SAM 2",
     ("NeRV يمثّل الفيديو شبكةً تأخذ رقم الإطار وتعطي الصورة. RIFE يولّد الإطارات البينية، و SAM 2 يفصل الأجسام ويتابعها، وكلها تحتاج كرت شاشة.",
      "NeRV represents a video as a network that takes the frame number and gives the picture. RIFE makes in-between frames and SAM 2 separates and follows objects; all need a graphics card."),
     ("الفكرة نفسها (الإطار = دالة في t) لكن الدالة أوزان لا تُقرأ. هنا الدالة معادلات تُقرأ وتُعدَّل باليد، على معالج عادي، وبدقة بكسلات أقل. و SAM 2 هو العلاج الطبيعي لأضعف حلقة هنا: فصل الأجسام.",
      "The same idea (a frame = a function of t), but the function is weights no one can read. Here the function is equations that can be read and edited by hand, on a plain processor, with less exact pixels. SAM 2 is the natural cure for the weakest link here: separating the objects.")),
]

LIMITS = [
    ("الجسم يجب أن يحمل نقشًا ظاهرًا. جسم بلون واحد تمامًا لا يُطابَق.", "An object needs a visible texture. One of a single flat colour cannot be matched."),
    ("الجسم الصلب فقط. ما يتغيّر شكله (مشاة، قماش، ماء) يتفتت إلى قطع كثيرة.", "Rigid objects only. Whatever changes shape (people walking, cloth, water) breaks into many pieces."),
    ("الدوران في مستوى الصورة فقط. كرة تتدحرج نحو الكاميرا لا تُنمذَج لفّتها.", "Turning in the picture's plane only. The spin of a ball rolling towards the camera is not modelled."),
    ("حركة الكاميرا صغيرة وبطيئة (حتى نحو 16 بكسل عن الإطار الأول).", "The camera's movement must be small and slow (up to about 16 px from the first frame)."),
    ("ظاهرة إضاءة واحدة، تتوسع بالشكل نفسه، وغير موجودة في الإطار الأول.", "One lighting phenomenon, spreading with the same shape, and absent from the first frame."),
    ("الارتداد يُتوقَّع فقط عن سطح شوهد شيء يرتد عنه. تصادم جسمين يُقاس بعد وقوعه ولا يُتوقَّع.", "A bounce is forecast only off a surface something was seen to bounce off. A hit between two objects is measured after it happens, not forecast."),
]

NUMBERS = dict(between_model="34.9", between_flow="43.2", storage_model="206", storage_db="35.3", storage_h264="30")


def page(language, mono="monospace"):
    """The help page as rich text, in Arabic ("ar") or English."""
    ar = language == "ar"
    direction = "rtl" if ar else "ltr"
    align = "right" if ar else "left"

    def say(a, b):
        text = (a if ar else b).format(**NUMBERS)
        return _upright(text) if ar else html.escape(text)

    def eq(text):  # "\n" in an equation: a new line
        lines = "<br>".join(f"{LRE}{html.escape(line)}{PDF}" for line in text.split("\n"))
        return f'<div dir="ltr" align="left" style="font-family:\'{mono}\', Menlo, Consolas, monospace; font-size:13px">{lines}</div>' if text else ""

    def heading(a, b):
        return f'<h2 dir="{direction}" align="{align}">{say(a, b)}</h2>'

    def para(a, b):
        return f'<p dir="{direction}" align="{align}">{say(a, b)}</p>'

    def table(headers, rows):
        cells = lambda tag, row, style="": "".join(f'<{tag} align="{align}" valign="top" {style}>{c}</{tag}>' for c in (row[::-1] if ar else row))
        head = cells("th", [say(*h) for h in headers], 'bgcolor="#e8e8e8"')
        body = "".join(f"<tr>{cells('td', row)}</tr>" for row in rows)
        return f'<table border="1" cellspacing="0" cellpadding="6" width="98%" style="border-color:#bbbbbb; border-collapse:collapse"><tr>{head}</tr>{body}</table>'

    out = [f'<h1 dir="{direction}" align="{align}">Phenomena Compact</h1>']
    out.append(para(
        "الفكرة: بدل تخزين كل إطار، نستخرج من الفيديو معادلات تصف ما يحدث فيه (حركة، إضاءة وظل)، ثم نعيد بناء الإطارات من هذه المعادلات. هذه الصفحة تشرح كيف يعمل النظام، وما الذي ينمذجه، ولماذا يصلح، وما الذي سبقه.",
        "The idea: instead of storing every frame, take from the video equations that describe what happens in it (motion, light and shadow), then rebuild the frames from those equations. This page explains how the system works, what it models, what it is good for, and what came before it."))
    out.append(para(
        "ما يُحفظ عن المقطع: صورة خلفية واحدة، قصاصة لكل جسم، وملف صغير من المعادلات (model.json).",
        "What is kept of a clip: one background picture, one cut-out per object, and a small file of equations (model.json)."))

    out.append(heading("1. كيف يعمل النظام", "1. How the system works"))
    out.append(table([("الخطوة", "Step"), ("ما يحدث فيها", "What happens")],
                     [[f"<b>{i + 1}. {say(a, b)}</b>", say(c, d)] for i, (a, b, c, d) in enumerate(STEPS)]))

    out.append(heading("2. الحركات المنمذجة ومعادلاتها", "2. The motions modelled and their equations"))
    out.append(para(
        "الزمن t بالإطارات، والمواضع بالبكسل. لكل جسم سلسلة من المقاطع الزمنية، ولكل مقطع معادلتان x(t) و y(t) من أحد الأنواع الآتية. العمود الأخير: القيمة المستخرَجة مقابل الحقيقية في فيديو مولَّد.",
        "Time t is in frames and places are in pixels. Each object has a chain of stretches of time, and each stretch has two equations, x(t) and y(t), of one of the kinds below. The last column: the value found against the true one in a generated clip."))
    out.append(table([("الظاهرة", "Phenomenon"), ("المعادلة", "Equation"), ("معناها", "What it means"), ("المقيس", "Measured")],
                     [[f"<b>{say(*name)}</b>", eq(formula), say(*means), say(*found)] for name, formula, means, found in MOTIONS]))

    out.append(heading("3. التغيّر اللوني: السطوع والإضاءة والظل", "3. Change of colour: brightness, light and shadow"))
    out.append(para(
        "اللون يتغيّر على مستويين: الصورة كلها (تعريض الكاميرا)، ومنطقة لها شكل (ظل أو بقعة ضوء). كلاهما معامل ضرب لكل لون، لا لون جديد، فيبقى نقش السطح تحته.",
        "Colour changes at two levels: the whole picture (the camera's exposure), and a region with a shape (a shadow or a patch of light). Both are a multiplier per colour, not a new colour, so the texture of the surface underneath stays."))
    out.append(table([("الجزء", "Part"), ("المعادلة", "Equation"), ("الشرح", "Explanation")],
                     [[f"<b>{say(*name)}</b>", eq(formula), say(*means)] for name, formula, means in COLOUR]))

    out.append(heading("4. التطبيقات، والحالة المناسبة لكل منها", "4. The applications, and the use each one suits"))
    out.append(para(
        "كل تطبيق مجرَّب على مقطع واحد على الأقل، وزرّه يظهر في صف «تطبيقات هذا المقطع» حين يُفتح المثال المناسب. الأرقام مقيسة هنا، والحكم بلا مجاملة.",
        "Each application was tried on at least one clip, and its button shows in the “Applications for this clip” row when the right example is open. The figures were measured here, and the verdict is plain."))
    out.append(table([("التطبيق", "Application"), ("الحالة المناسبة", "The use it suits"), ("النتيجة المقيسة", "Measured result"), ("الحكم والحدود", "Verdict and limits")],
                     [[f"<b>{say(*name)}</b><br>{say('الزر: ', 'Button: ')}{say(*button)}", say(*suits), say(*found), say(*verdict)] for name, button, suits, found, verdict in APPLICATIONS]))
    out.append(para(
        "الخلاصة: قيمة الفكرة في المعادلات نفسها (قياس، تنبؤ، تحرير، تفسير)، لا في إعادة بناء البكسلات، ففيها تتفوق التقنيات الموجودة.",
        "In short: the value of the idea is in the equations themselves (measuring, forecasting, editing, explaining), not in rebuilding pixels, where the existing techniques are better."))

    out.append(heading("5. أفكار مشابهة نُفِّذت من قبل", "5. Similar ideas that already exist"))
    out.append(para(
        "الفكرة ليست معزولة: أجزاء منها تعمل منذ عقود داخل مشفّرات الفيديو وأنظمة التتبع. العمود الأخير يقول ما المشترك وما المختلف هنا.",
        "The idea does not stand alone: parts of it have worked for decades inside video encoders and tracking systems. The last column says what is shared and what is different here."))
    out.append(table([("الفكرة", "The idea"), ("أين توجد", "Where it exists"), ("ما تفعله", "What it does"), ("المشترك والمختلف هنا", "Shared and different here")],
                     [[f"<b>{say(*name)}</b>", eq(where), say(*does), say(*differs)] for name, where, does, differs in SIMILAR]))
    out.append(para(
        "MPEG-4 اسم لعائلة: الجزء 2 منه (1999) فيه الترميز بالأجسام، والجزء 10 منه هو H.264 نفسه (2003)، وهو الذي تكتبه أغلب الكاميرات والهواتف اليوم.",
        "MPEG-4 names a family: its Part 2 (1999) has object-based coding, and its Part 10 is H.264 itself (2003), the one most cameras and phones write today."))

    out.append(heading("6. الحدود الحالية", "6. Present limits"))
    out.append(f'<ul dir="{direction}">' + "".join(f'<li dir="{direction}" align="{align}">{say(a, b)}</li>' for a, b in LIMITS) + "</ul>")
    return f'<html><body dir="{direction}" style="font-size:14px">' + "".join(out) + "</body></html>"


def markdown():
    """The English help page as Markdown, for docs/HELP.md."""
    say = lambda pair: pair[1].format(**NUMBERS)
    cell = lambda text: text.replace("|", "\\|").replace("\n", "<br>")
    code = lambda text: "<br>".join(f"`{line.strip()}`" for line in text.split("\n")) if text else ""

    def table(headers, rows):
        lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
        lines += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]
        return "\n".join(lines)

    out = ["# Phenomena Compact: help", "",
           "This is the text of the Help button in the app (`guide.py` holds it in Arabic and English).", "",
           "The idea: instead of storing every frame, take from the video equations that describe what happens in it "
           "(motion, light and shadow), then rebuild the frames from those equations.", "",
           "What is kept of a clip: one background picture, one cut-out per object, and a small file of equations (`model.json`).", "",
           "## 1. How the system works", "",
           table(["Step", "What happens"], [[f"**{i + 1}. {b}**", d] for i, (a, b, c, d) in enumerate(STEPS)]), "",
           "## 2. The motions modelled and their equations", "",
           "Time t is in frames and places are in pixels. Each object has a chain of stretches of time, and each stretch "
           "has two equations, x(t) and y(t), of one of the kinds below. The last column: the value found against the "
           "true one in a generated clip.", "",
           table(["Phenomenon", "Equation", "What it means", "Measured"],
                 [[f"**{say(n)}**", code(f), say(m), say(r)] for n, f, m, r in MOTIONS]), "",
           "## 3. Change of colour: brightness, light and shadow", "",
           "Colour changes at two levels: the whole picture (the camera's exposure), and a region with a shape "
           "(a shadow or a patch of light). Both are a multiplier per colour, not a new colour, so the texture of the "
           "surface underneath stays.", "",
           table(["Part", "Equation", "Explanation"], [[f"**{say(n)}**", code(f), say(m)] for n, f, m in COLOUR]), "",
           "## 4. The applications, and the use each one suits", "",
           "Each application was tried on at least one clip, and its button shows in the app when the right example is open.", "",
           table(["Application", "The use it suits", "Measured result", "Verdict and limits"],
                 [[f"**{say(n)}**<br>Button: {say(b)}", say(u), say(r), say(v)] for n, b, u, r, v in APPLICATIONS]), "",
           "In short: the value of the idea is in the equations themselves (measuring, forecasting, editing, "
           "explaining), not in rebuilding pixels, where the existing techniques are better.", "",
           "## 5. Similar ideas that already exist", "",
           "Parts of the idea have worked for decades inside video encoders and tracking systems. The last column says "
           "what is shared and what is different here.", "",
           table(["The idea", "Where it exists", "What it does", "Shared and different here"],
                 [[f"**{say(n)}**", code(w), say(d), say(x)] for n, w, d, x in SIMILAR]), "",
           "MPEG-4 names a family: its Part 2 (1999) has object-based coding, and its Part 10 is H.264 itself (2003), "
           "the one most cameras and phones write today.", "",
           "## 6. Present limits", ""]
    out += [f"- {b}" for a, b in LIMITS]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    print(markdown(), end="")
