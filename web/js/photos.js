// The photographs a report was made from, with the measured marks drawn on them.
//
// This is the part of the page that can be checked by eye: every shape here is a
// bounding box the detector recorded, in the view it recorded it in. Nothing is
// placed from a questionnaire answer, from a guess about symmetry, or from the
// 3D head - if a mark is in the wrong place, the measurement is wrong, and that
// is the point of showing it.
//
// Two kinds of shape, because they are two different claims:
//
//   a spot   - a small ring around something measured at that place
//   an area  - a soft wash over the subregion a measurement was taken across,
//              which is not the outline of anything that was seen
//
// Drawing both as the same hard ring was the first version, and it read as
// seventy-odd competing circles. Washes sit behind, quiet; rings sit in front,
// small and crisp. The eye gets the areas as context and the spots as detail,
// which is the order they deserve.
//
// The page only has photographs on a developer machine, served from samples/ by
// serve.py. A report never names a file, so the paths come from data/samples.json.

const SVG = 'http://www.w3.org/2000/svg';

const VIEW_TITLES = {
  front: 'Front',
  left_profile: 'Left side',
  right_profile: 'Right side',
};

/** Boxes this finding recorded in this view, as {cx, cy, rx, ry} in 0..1 of the image. */
function shapesFor(finding, viewId) {
  return (finding.bounding_boxes || [])
    .filter((b) => b.view_id === viewId && Array.isArray(b.box) && b.box.length === 4)
    .map(({ box: [x0, y0, x1, y1] }) => ({
      cx: (x0 + x1) / 2,
      cy: (y0 + y1) / 2,
      rx: Math.abs(x1 - x0) / 2,
      ry: Math.abs(y1 - y0) / 2,
    }));
}

function ellipse(shape, { minRadius }) {
  const node = document.createElementNS(SVG, 'ellipse');
  node.setAttribute('cx', (shape.cx * 1000).toFixed(1));
  node.setAttribute('cy', (shape.cy * 1000).toFixed(1));
  node.setAttribute('rx', Math.max(minRadius, shape.rx * 1000).toFixed(1));
  node.setAttribute('ry', Math.max(minRadius, shape.ry * 1000).toFixed(1));
  return node;
}

export function createPhotoPanel(host, { photos, report, marks, onSelect, onHover }) {
  const byId = new Map(marks.map((m) => [m.id, m]));
  const drawn = [];
  host.replaceChildren();

  const views = Object.keys(VIEW_TITLES).filter((v) => photos[v]);
  if (!views.length) return null;

  let spotCount = 0;
  let areaCount = 0;

  for (const viewId of views) {
    const figure = document.createElement('figure');
    figure.className = 'photo';

    const wrap = document.createElement('div');
    wrap.className = 'photo-wrap';
    const image = document.createElement('img');
    image.src = photos[viewId];
    image.alt = `${VIEW_TITLES[viewId]} photograph, with the measured marks drawn on it`;
    image.loading = 'lazy';

    // An SVG over the image rather than a canvas: it scales with the image at
    // any size, and each shape stays an element that can be highlighted.
    const svg = document.createElementNS(SVG, 'svg');
    svg.setAttribute('viewBox', '0 0 1000 1000');
    svg.setAttribute('preserveAspectRatio', 'none');
    svg.classList.add('photo-marks');

    // Areas behind, spots in front, always - so a wash can never hide a ring.
    const areaLayer = document.createElementNS(SVG, 'g');
    areaLayer.classList.add('layer-areas');
    const spotLayer = document.createElementNS(SVG, 'g');
    spotLayer.classList.add('layer-spots');

    let here = 0;
    for (const finding of report.findings) {
      const mark = byId.get(finding.finding_id);
      if (!mark) continue;
      const isSpot = (finding.spots || []).length > 0;

      for (const shape of shapesFor(finding, viewId)) {
        const node = ellipse(shape, { minRadius: isSpot ? 7 : 16 });
        node.dataset.id = finding.finding_id;
        node.addEventListener('click', () => onSelect && onSelect(finding.finding_id));
        // Hover is how the patient page explains a mark. Pointer events, not
        // mouse ones, so a stylus and a finger reach it too; `pointerleave`
        // reports null so the caller can put its panel back how it was.
        node.addEventListener('pointerenter', (event) => onHover && onHover(finding.finding_id, event));
        node.addEventListener('pointerleave', () => onHover && onHover(null));
        // The same for a keyboard: a mark nobody can tab to is a mark a
        // screen-reader user is simply not told about.
        node.setAttribute('tabindex', '0');
        node.setAttribute('role', 'button');
        node.setAttribute('aria-label', mark.label);
        node.addEventListener('focus', (event) => onHover && onHover(finding.finding_id, event));
        node.addEventListener('blur', () => onHover && onHover(null));

        if (isSpot) {
          node.classList.add('photo-mark', 'spot');
          node.setAttribute('stroke', mark.color);
          spotLayer.append(node);
          spotCount += 1;
        } else {
          node.classList.add('photo-mark', 'area');
          node.setAttribute('fill', mark.color);
          node.setAttribute('stroke', mark.color);
          areaLayer.append(node);
          areaCount += 1;
        }
        drawn.push({ id: finding.finding_id, element: node, isSpot });
        here += 1;
      }
    }

    svg.append(areaLayer, spotLayer);
    wrap.append(image, svg);
    const caption = document.createElement('figcaption');
    caption.textContent = here
      ? `${VIEW_TITLES[viewId]} — ${here} measurement${here === 1 ? '' : 's'} drawn here`
      : `${VIEW_TITLES[viewId]} — nothing was measured in this view`;
    figure.append(wrap, caption);
    host.append(figure);
  }

  let visibleIds = null;
  const showing = { spot: true, area: true };

  function apply() {
    for (const { id, element, isSpot } of drawn) {
      const kindOn = isSpot ? showing.spot : showing.area;
      const filterOn = visibleIds == null || visibleIds.has(id);
      element.style.display = kindOn && filterOn ? '' : 'none';
    }
  }

  return {
    /** Lift one finding out of the rest; pass null to settle them all back. */
    highlight(id) {
      for (const { id: markId, element } of drawn) {
        element.classList.toggle('on', id != null && markId === id);
        element.classList.toggle('off', id != null && markId !== id);
      }
    },
    /** Hide what the category and severity filters hide. */
    setFilter(ids) {
      visibleIds = ids;
      apply();
    },
    /** Show or hide a whole kind: 'spot' or 'area'. */
    setKind(kind, on) {
      showing[kind] = on;
      apply();
    },
    counts: { spots: spotCount, areas: areaCount },
  };
}

export { VIEW_TITLES };
