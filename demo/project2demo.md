# Project 2 Midway Demo

### CEG6500 - Xavier Wattermann

---
layout: two-cols-header
---

# Project Explained

::left::

<v-clicks>

- Galaxy images produced by NASA's HST or JWST compress ~13 billion years of depth in "only" a 2D image. 
- Galaxy sizes vary dramatically, which can be lost in 2D images.
- Likewise, the distance a galaxy is from us cannot be determined by size or brightness alone; smaller doesn't necessarily mean farther away.

</v-clicks>



::right::

<figure class="flex flex-col items-center pt-2 pl-4">
  <img 
    src="./hubble.jpg" 
    class="rounded-lg shadow-lg w-75 aspect-square object-cover" 
    alt="Hubble Ultra Deep Field"
  />
  <figcaption class="text-xs text-gray-400 mt-2 text-center">
    Source: NASA, ESA, and STScI (Hubble Ultra Deep Field)
  </figcaption>
</figure>


---

# Background: Redshift

<div class="grid grid-cols-3 gap-6 items-start mt-4">

<div class="col-span-2 space-y-4">

<v-clicks>

- **Definition** As light travels across our expanding universe, space itself stretches the light waves toward longer, redder wavelengths.
- **The General Rule:** The farther a galaxy is from us, the more space has expanded during its journey, and the redder its light appears.
- **Why it matters for this project:** Redshift provides the **missing 3rd dimension (depth)**. It acts like a cosmic depth sensor—turning a flat, 2D photograph into an interactive 3D universe you can fly through.

</v-clicks>

</div>

<div class="col-span-1 bg-white/5 p-4 rounded-lg border border-white/10 text-xs text-gray-300">
  <div class="font-semibold text-white mb-2 text-sm">In Short</div>
  A 2D photo only tells us <i>where</i> a galaxy appears on the sky; <b>redshift tells us how far away it actually is</b>.
</div>

</div>

<div class="absolute bottom-6 left-14 text-[11px] text-gray-400">
  Source: NASA / STScI — <i>Webb Science Reference: What is Redshift?</i> (webbtelescope.org)
</div>

---

# Tech Stack

Python was the main language I used, alongside the following libraries:

- [`plotly`](https://plotly.com/examples/) -> Main visualization tool

- `numpy` / `scipy` -> Used for data filtering, calculations 

- `astropy` -> Specific astronomy based calculations

---

# Part I - Data Processing and Filtering
One of my main goals with this project is to make it extensible; being able to "plug and play" different datasets

<div class="text-xs text-gray-300 space-y-1 mb-2">
  <p></p>
  <p>Starting dataset: <i>Ultraviolet Hubble Ultra Deep Field (UVUDF)</i> from HST (~10,000 sources).</p>
  <p>Filtered down from <b>90 keys</b> (e.g, column headers) to 10 essential fields </p>
</div>

<div class="table-compact">

| Header | Full Name | Type | Description |
| :--- | :--- | :--- | :--- |
| `ID` | Catalog ID | Integer | Unique identifier for each galaxy in the catalog (e.g. `UVUDF-20253`). |
| `RA` | Right Ascension | Float (deg) | Celestial longitude; maps to horizontal coordinate in the 3D viewing frustum. |
| `DEC` | Declination | Float (deg) | Celestial latitude; maps to vertical coordinate in the 3D viewing frustum. |
| `SPECZ` | Spectroscopic Redshift | Float | Ground-truth redshift measured from spectral emission/absorption lines. |
| `Z_BPZ` | Photometric Redshift | Float | Bayesian estimated redshift from multi-band color template fitting. |
| `MAG_F775W` | Optical Red Magnitude | Float | Observed brightness in the F775W filter; proxy for stellar mass and flux. |
| `FWHM` | Full Width Half Max | Float (px) | Observed angular size; converted to physical diameter via $d_A(z)$. |
| `ELLIPTICITY` | Ellipticity | Float (0–1) | Galaxy elongation ($e = 1 - b/a$) for morphology rendering. |
| `THETA` | Position Angle | Float (deg) | Major-axis celestial orientation angle ($-90^\circ$ to $+90^\circ$). |
| `STAR` | Stellarity Classifier | Int (0/1) | Flag separating foreground stars (`1`) from background galaxies (`0`). |

</div>

<style>
.table-compact table {
  font-size: 0.77rem;
  line-height: 1.35;
  width: 100%;
}
.table-compact th {
  padding: 3px 6px !important;
  font-weight: 600;
}
.table-compact td {
  padding: 2.5px 6px !important;
}
</style>



---

# Next Step Improvements
<v-clicks>

 - Different "views"; have a view showing relative size of the galaxies.

 - Include different datasets. 

 - Better navigation; add key support.

</v-clicks>


---

# Improvements made since Midway Demo
<v-clicks>

 - Added multiple datasets. 

 - Added different "sorting" to adjust the node sizes

 - Added keyboard support for navigation

 - Added Filaments


</v-clicks>


---


# Improvements

<v-clicks>

- Fix filaments bugs.
- Add visual images of the galaxies.

</v-clicks>

<div class="relative pt-2 pl-4">
  <figure v-click="[3, 4]" class="flex flex-col items-center">
    <img 
      src="./hubble.jpg" 
      class="rounded-lg shadow-lg w-75 aspect-square object-cover" 
      alt="Hubble Ultra Deep Field"
    />
    <figcaption class="text-xs text-gray-400 mt-2 text-center">
      Source: NASA, ESA, and STScI (Hubble Ultra Deep Field)
    </figcaption>
  </figure>

  <figure v-click="4" class="flex flex-col items-center absolute inset-0 pt-2 pl-4">
    <img 
      src="./jwst.jpg" 
      class="rounded-lg shadow-lg w-75 aspect-square object-cover" 
      alt="JWST"
    />
  </figure>
</div>