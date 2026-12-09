#let manifest = json(sys.inputs.at("numbers", default: "numbers.json"))
#let synthetic = manifest.meta.at("synthetic", default: false)

#let bootstrap-draws = {
  let digits = str(manifest.meta.bootstrap_resamples).clusters()
  let groups = digits.rev().chunks(3).rev()
  groups.map(group => group.rev().join()).join(",")
}

#let lookup(key) = {
  if key not in manifest.numbers {
    panic("Missing numbers.json key: " + key)
  }
  manifest.numbers.at(key)
}

#let decimal(value, digits, censored: false) = {
  // A censored half-life stores the last observable lag G − 1; the true lag is larger.
  let value = if censored { value + 1 } else { value }
  // Round the shortest decimal form of the number, not its binary float: 0.575 → 0.58.
  let scaled = int(calc.round(std.decimal(str(value)) * calc.pow(10, digits)))
  let bound = if censored { "≥ " } else { "" }
  let sign = bound + if scaled < 0 { "-" } else { "" }
  let magnitude = str(calc.abs(scaled))
  if digits == 0 {
    return sign + magnitude
  }
  let padded = "0" * calc.max(0, digits + 1 - magnitude.len()) + magnitude
  let split = padded.len() - digits
  sign + padded.slice(0, split) + "." + padded.slice(split)
}

#let estimate(result, digits) = {
  if result.value == none { return "undefined" }
  decimal(result.value, digits, censored: result.at("censored", default: false))
}

#let num(key, digits: 2) = estimate(lookup(key), digits)
#let ci(key, digits: 2) = {
  let result = lookup(key)
  let point = estimate(result, digits)
  if result.low == none or result.high == none { return point }
  let low = decimal(result.low, digits, censored: result.at("low_censored", default: false))
  let high = decimal(result.high, digits, censored: result.at("high_censored", default: false))
  point + " [" + low + ", " + high + "]"
}
#let pct(key, digits: 0) = {
  let result = lookup(key)
  if result.value == none { return "undefined" }
  decimal(result.value * 100, digits, censored: result.at("censored", default: false)) + "%"
}
#let n(key) = str(lookup(key).n_lineages)

#let ink = rgb("162333")
#let muted = rgb("47596a")

#let report(body) = {
  set page(
    paper: "a4",
    margin: (x: 21mm, top: 24mm, bottom: 21mm),
    numbering: "1",
    header: if synthetic {
      align(right, text(font: "New Computer Modern", size: 9pt, weight: "bold",
        fill: rgb("a42820"), [SYNTHETIC DATA]))
    },
  )
  set text(font: "Libertinus Serif", size: 10.5pt, fill: ink, lang: "en")
  set par(leading: 0.61em)
  show heading.where(level: 1): set text(size: 13pt)
  show figure.caption: set text(size: 9pt, fill: muted)
  body
}

#let report-title(body) = block(below: 9pt, text(size: 22pt, weight: "bold", body))

#let tiling-figure() = {
  // Match the panels rendered by analysis.plots.tiling_maps, including unpooled cells.
  let panels = regex("^e1/(neutral|cdt|fdt)-(selfish|lineage-clause)$")
  let count = manifest.meta.cells.pairs().filter(pair => pair.first().match(panels) != none)
    .fold(0, (total, pair) => total + pair.last().lineage_count)
  let art = if synthetic {
    block(width: 100%, height: 94.5mm, fill: rgb("eef0f2"), stroke: 0.65pt + rgb("d5d9de"),
      align(center + horizon, text(fill: muted, [Tiling map placeholder])))
  } else {
    image("figures/f2-tiling-maps.png", width: 100%, alt: "Cooperation by generation pair across E1 conditions")
  }
  figure(art, kind: image, caption: [
    Tiling maps across E1 conditions (#count lineages across the displayed panels).
  ])
}
