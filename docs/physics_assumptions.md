# Physics

What VideoRadarSim computes, in the order of the signal. Everything here is checked by `tests/test_physics.py`.

World axes: x to the right as seen from the radar, y away from it, z up, in metres. The floor is at z = 0.

## 1. The body

The skin is a set of about 4000 points on elliptic cylinders and ellipsoids around the 26 joints. Their sizes are fractions of the
height of the person (Drillis & Contini 1966; Winter 2009). A point stays at the same place of the skin over time. You can use your
own mesh instead; faces that look inwards are turned. `motion.with_mesh()` joins the same parts to one closed surface of about 12,000
triangles that bends with the skeleton. It has no face, fingers or clothes.

## 2. Which points answer, and how strongly

- **Hidden points.** Only points that face the radar with nothing in front of them count (depth buffer).
- **Echo area.** Skin and clothes are rough compared with a wavelength of 4 to 5 mm. The Kirchhoff approximation gives
  sigma0 = |R|² exp(−tan²θ / 2s²) / (2s² cos⁴θ) per square metre, with |R|² = 0.4 and the r.m.s. slope s = 0.4 by default.
  A smooth sphere then has its textbook echo area πa²|R|².
- **Phase.** Every skin point has its own random phase that moves with it. This gives speckle, as in real data.

## 3. The signal

For one path with the delay τ the mixer output is `exp(j 2π (f0 + B t / T) τ)`.

- **Distances** are the true ones from every transmitter to the point and back to every receiver, so there is no far-field
  assumption, and height counts as well as direction.
- **Movement** within a frame is a parabola in time; the beat frequency follows it.
- **TDM-MIMO.** The transmitters take turns, so a moving point has a phase step between them, as in a real radar.
- **Level.** Radar equation: P = Pt G² λ² σ / ((4π)³ R⁴), an antenna pattern with the given beam width, and thermal noise
  k T F fs. There is no normalisation per frame: a person farther away is really weaker.

## 4. The room (off by default)

| Setting | Meaning |
|---|---|
| `floor` | Reflection at the floor, by mirror images: body → floor → radar and the reverse, and twice over the floor |
| `wall` | The person hides a part of the wall behind, which shows up at the distance of the wall (Babinet's principle) |
| `diffuse` | Radar → body → wall or ceiling → radar and the reverse, by Monte Carlo integration |
| `width`, `back`, `height`, `x` | Size of the room, and where its middle is |
| `static` | Adds the echoes of the room itself: mirror images of the radar in floor, walls, ceiling, edges and corners, and the diffuse echoes of walls and ceiling |
| `boxes` | Furniture and pillars; their echoes are part of `static` |

`Room.random(seed)` draws a new room. Use another one for every recording: a network that has seen one room learns its echoes.

## 5. Not included

| Effect | Consequence |
|---|---|
| Shadows and echoes between furniture and the person | Boxes only add constant echoes. They do not hide the person or each other, and the person does not hide them |
| Clothing, hair, phones, keys | One material for the whole body |
| Micro-motion of heart and lungs | Not suitable for vital signs |
| Phase noise, coupling between antennas, gain and phase errors | Side lobes are cleaner than in a real radar |
| More than one person | One body per simulation; signals without noise may be added up, but then nobody hides anybody else |

## Resolution

`bandwidth_hz` is the bandwidth **while the ADC samples**, not that of the whole ramp. Only this part gives range resolution:
c / 2B. Data sheets and papers often quote the whole ramp.
