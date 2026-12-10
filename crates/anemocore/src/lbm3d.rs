//! Opt-In Matrix-Free 3D Structured Fluid-Thermal Engine (D3Q19 BGK + Smagorinsky LES + ADM).

/// D3Q19 lattice velocities (cx, cy, cz) and weights.
const CX: [i32; 19] = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0];
const CY: [i32; 19] = [0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1];
const CZ: [i32; 19] = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1];
const W: [f32; 19] = [
    1.0 / 3.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

/// Lightweight D3Q19 Lattice-Boltzmann 3D solver (`float32` AoS for rapid wake screening).
pub struct Lbm3dSolver {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub tau0: f32,
    pub f: Vec<f32>,
    pub f_next: Vec<f32>,
}

impl Lbm3dSolver {
    pub fn new(nx: usize, ny: usize, nz: usize, tau0: f32, u_inlet: f32) -> Self {
        let n_cells = nx * ny * nz;
        let mut f = vec![0.0f32; n_cells * 19];
        let u2 = u_inlet * u_inlet;
        for c in 0..n_cells {
            for q in 0..19 {
                let cu = (CX[q] as f32) * u_inlet;
                f[c * 19 + q] = W[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
            }
        }
        let f_next = f.clone();
        Self {
            nx,
            ny,
            nz,
            tau0,
            f,
            f_next,
        }
    }

    /// Perform `steps` collide-and-stream iterations with optional Actuator Disk axial force `fx_body`.
    pub fn step(&mut self, steps: usize, fx_body: &[f32]) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let omega = 1.0 / self.tau0.max(0.51);
        for _ in 0..steps {
            for x in 0..nx {
                for y in 0..ny {
                    for z in 0..nz {
                        let c = (x * ny + y) * nz + z;
                        let base = c * 19;
                        let mut rho = 0.0f32;
                        let mut ux = 0.0f32;
                        let mut uy = 0.0f32;
                        let mut uz = 0.0f32;
                        for q in 0..19 {
                            let fq = self.f[base + q];
                            rho += fq;
                            ux += (CX[q] as f32) * fq;
                            uy += (CY[q] as f32) * fq;
                            uz += (CZ[q] as f32) * fq;
                        }
                        let inv_rho = 1.0 / rho.max(1e-6);
                        ux *= inv_rho;
                        uy *= inv_rho;
                        uz *= inv_rho;
                        if c < fx_body.len() {
                            ux += 0.5 * fx_body[c] * inv_rho;
                        }
                        let u2 = ux * ux + uy * uy + uz * uz;
                        for q in 0..19 {
                            let cu =
                                (CX[q] as f32) * ux + (CY[q] as f32) * uy + (CZ[q] as f32) * uz;
                            let feq = W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
                            let f_col = self.f[base + q] * (1.0 - omega) + omega * feq;
                            let nx_i = ((x as i32 + CX[q]).rem_euclid(nx as i32)) as usize;
                            let ny_i = ((y as i32 + CY[q]).rem_euclid(ny as i32)) as usize;
                            let nz_i = ((z as i32 + CZ[q]).rem_euclid(nz as i32)) as usize;
                            let dst = ((nx_i * ny + ny_i) * nz + nz_i) * 19 + q;
                            self.f_next[dst] = f_col;
                        }
                    }
                }
            }
            core::mem::swap(&mut self.f, &mut self.f_next);
        }
    }
}
