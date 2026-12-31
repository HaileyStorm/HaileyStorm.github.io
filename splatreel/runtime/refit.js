// Fit the last trusted shape to fresh image-space landmarks without using
// an invalid model pose. The 6 unknowns are a small rotation about the
// centroid and a translation. Reject a singular or unmatched observation.
function solve(a) {
    for (let i = 0; i < 6; ++i) {
        let pivot = i;
        for (let j = i+1; j < 6; ++j) {
            if (Math.abs(a[j][i]) > Math.abs(a[pivot][i])) pivot = j;
        }
        if (Math.abs(a[pivot][i]) < 1e-12) return null;
        [a[pivot], a[i]] = [a[i], a[pivot]];
        for (let k = 6; k >= i; --k) a[i][k] /= a[i][i];
        for (let j = 0; j < 6; ++j) {
            if (j === i) continue;
            for (let k = 6; k >= i; --k) a[j][k] -= a[j][i] * a[i][k];
        }
    }
    return a.map(row => row[6]);
}

export function refitPose(last, face, camera) {
    const {points, sigma} = face;
    const n = 729;
    if (points?.length !== 2*n || sigma?.length !== n || !points.every(Number.isFinite)
        || !sigma.every(x => x >= 0 && Number.isFinite(x))
        || sigma.filter(x => x <= .018).length <= n/2) return null;
    const fx = camera[0], fy = camera[4], cx = camera[2], cy = camera[5];
    const weights = Float64Array.from(sigma, s => 1/(1+(s/0.01)**2));
    const rays = new Float64Array(n*2), xyz = Float64Array.from(last);
    let x0 = 0, y0 = 0, z0 = 0, left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
    let dx = 0, dy = 0;
    for (let i=0; i<n; ++i) {
        const p = 3*i, x = points[2*i], y = points[2*i+1];
        left = Math.min(left,x); right = Math.max(right,x);
        top = Math.min(top,y); bottom = Math.max(bottom,y);
        x0 += xyz[p]; y0 += xyz[p+1]; z0 += xyz[p+2];
        dx += x - (cx + fx*xyz[p]/xyz[p+2]);
        dy += y - (cy + fy*xyz[p+1]/xyz[p+2]);
        rays[2*i] = (x-cx)/fx;
        rays[2*i+1] = (y-cy)/fy;
    }
    const extent = Math.max(right-left, bottom-top);
    if (extent < 1 || Math.hypot(dx, dy)/n > 0.45*extent) return null;
    x0 /= n; y0 /= n; z0 /= n;
    const startDepth = z0;
    for (let p=0; p<xyz.length; p+=3) {
        xyz[p] -= x0; xyz[p+1] -= y0; xyz[p+2] -= z0;
    }
    const a = Array.from({length:6}, () => new Float64Array(7));
    function constrain(row, weight) {
        for (let j=0; j<6; ++j) {
            const v = row[j]*weight;
            for (let k=0; k<7; ++k) a[j][k] += row[k]*v;
        }
    }
    for (let t=0; t<8; ++t) {
        for (const row of a) row.fill(0);
        for (let i=0; i<n; ++i) {
            const p = 3*i, x = xyz[p], y = xyz[p+1], z = xyz[p+2];
            const u = rays[2*i], v = rays[2*i+1];
            const rx = u*(z0+z) - (x0+x), ry = v*(z0+z) - (y0+y);
            const weight = weights[i]/Math.max(1, Math.hypot(rx*fx,ry*fy)/(.04*extent*z0));
            constrain([-u*y,z+u*x,-y,1,0,-u,rx],weight);
            constrain([-z-v*y,v*x,x,0,1,-v,ry],weight);
        }
        const step = solve(a);
        if (!step || !step.every(Number.isFinite)) return null;
        const [u,v,w] = step, theta = Math.hypot(u,v,w);
        if (theta > .65) return null;
        const c = theta < 1e-8 ? 1 : Math.sin(theta)/theta;
        const s = theta < 1e-8 ? .5 : (1-Math.cos(theta))/(theta*theta);
        // Rodrigues' formula. Retain the rigid fit for the next frame.
        for (let p=0; p<xyz.length; p+=3) {
            const x = xyz[p], y = xyz[p+1], z = xyz[p+2];
            const a = v*z-w*y, b = w*x-u*z, d = u*y-v*x;
            xyz[p] += c*a+s*(v*d-w*b);
            xyz[p+1] += c*b+s*(w*a-u*d);
            xyz[p+2] += c*d+s*(u*b-v*a);
        }
        x0 += step[3]; y0 += step[4]; z0 += step[5];
        if (z0 <= .65*startDepth || z0 >= 1.5*startDepth) return null;
        if (Math.hypot(...step) < 1e-6) break;
    }
    for (let p=0; p<xyz.length; p+=3) {
        xyz[p] += x0; xyz[p+1] += y0; xyz[p+2] += z0;
    }
    return {xyz, weights, tolerance:extent*.065};
}
