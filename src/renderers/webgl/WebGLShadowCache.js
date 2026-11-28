// YEOU: layered shadow-map cache for a single directional light (fork-only, off by default).
//
// Why: in a large scene most shadow casters never change, yet upstream redraws every caster into the shadow map
// whenever the map is updated. This cache keeps three layers and redraws only what changed, in the spirit of
// virtual shadow map page caching:
//   - static layer: casters that have not changed for `quiet` seconds. Kept in cacheS (colour only, the map's packed
//     RGBA depth). Redrawn when invalidate('full') is called, when a pinned caster changed `pinDelay` seconds ago, or
//     partially (drawStaticDiff) when the shadow camera only slid by whole texels and / or a few known casters changed.
//   - sway layer: casters whose shape changes inside the shader (wind). The app calls invalidateSway() on its own
//     schedule; the layer is drawn over cacheS and kept in cacheW.
//   - dynamic layer: casters whose matrixWorld, instance matrix version, instance count, geometry or visibility changed
//     recently, plus skinned meshes (their pose is not visible from the outside). Drawn every update over a restored
//     cache. With `contrib`, only casters whose shadow can reach the view are drawn, and only the touched rectangle of
//     the map is restored.
// Restoring a cache draws one full-screen triangle that copies the colour and writes the depth unpacked from it, so the
// following draws depth-test against it exactly like against a fully drawn map.
//
// Layers are chosen per object through layerOf(object) (default: object.shadowLayer), inherited by descendants:
//   'static' (pinned: changes never move it to the dynamic layer, they trigger a delayed static redraw),
//   'lod'    (pinned, and its own count / instance matrix / visible flag are ignored: level-of-detail swaps are not
//             changes; only ancestor visibility and its matrixWorld are; its boundingSphere must cover every level),
//   'sway', 'dynamic', or undefined (auto).
// Instanced meshes whose instance matrices are world positions can opt into per-instance contribution culling with
// cullPadOf(mesh) (default: mesh.shadowCullPad), the extra radius in world units.
//
// Constraints: one directional light with one viewport, orthographic shadow camera, non-VSM, RGBA packed depth
// (upstream default). Anything else falls back to the upstream path (render() returns false).

import { AlwaysDepth, DoubleSide, DynamicDrawUsage, NearestFilter, NoBlending, VSMShadowMap } from '../../constants.js';
import { WebGLRenderTarget } from '../WebGLRenderTarget.js';
import { ShaderMaterial } from '../../materials/ShaderMaterial.js';
import { BufferAttribute } from '../../core/BufferAttribute.js';
import { BufferGeometry } from '../../core/BufferGeometry.js';
import { InstancedBufferAttribute } from '../../core/InstancedBufferAttribute.js';
import { Mesh } from '../../objects/Mesh.js';
import { InstancedMesh } from '../../objects/InstancedMesh.js';
import { Matrix4 } from '../../math/Matrix4.js';
import { Vector2 } from '../../math/Vector2.js';
import { Vector3 } from '../../math/Vector3.js';
import { Vector4 } from '../../math/Vector4.js';
import { Frustum } from '../../math/Frustum.js';

// Instanced meshes with more instances than this are not measured (always drawn, unknown bounds).
const MAX_BOUND_INST = 2000;
// Padding (texels) around a dynamic caster's map rectangle.
const RECT_PAD = 3;
// Restore the whole map when the dynamic rectangles cover more than this fraction.
const RECT_FULL_K = 0.7;
// Partial static redraw: redraw everything when the dirty rectangles cover more than this fraction.
const DIFF_FULL_K = 0.55;
// Partial static redraw: merge into one rectangle beyond this many (one shadow pass per rectangle).
const DIFF_MAX_RECTS = 6;
// Bounding sphere padding of baked casters (scale, plus metres); same as the contribution test.
const BAKE_PAD_K = 1.15;
const BAKE_PAD_M = 0.3;
// Skinned meshes: the bind-pose sphere is grown this much (limbs may reach out).
const SKIN_PAD_K = 1.5;
const SKIN_PAD_M = 1;
// Radius marker: draws nothing (instanced mesh with zero instances).
const EMPTY_R = - 2;

// Old and new projection*view differ only by a whole-texel slide: returns [ sx, sy ] such that old texel p is new
// texel p + s, or null.
function vpShift( oldE, newE, w, h ) {

	const idx = [ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15 ];

	for ( let k = 0; k < idx.length; k ++ ) {

		const i = idx[ k ];
		const a = oldE[ i ], b = newE[ i ];
		if ( Math.abs( a - b ) > 1e-9 * Math.max( 1, Math.abs( a ), Math.abs( b ) ) ) return null;

	}

	if ( Math.abs( oldE[ 14 ] - newE[ 14 ] ) > 1e-6 ) return null;

	const sx = ( ( newE[ 12 ] - oldE[ 12 ] ) * w ) / 2;
	const sy = ( ( newE[ 13 ] - oldE[ 13 ] ) * h ) / 2;
	const rx = Math.round( sx ), ry = Math.round( sy );
	if ( Math.abs( sx - rx ) > 1e-3 || Math.abs( sy - ry ) > 1e-3 ) return null;
	return [ rx, ry ];

}

// Strips uncovered by sliding the cache by [ sx, sy ]. Rectangles are [ x0, y0, x1, y1 ) in texels.
function shiftStrips( sx, sy, w, h ) {

	if ( Math.abs( sx ) >= w || Math.abs( sy ) >= h ) return [[ 0, 0, w, h ]];
	const out = [];
	if ( sx > 0 ) out.push( [ 0, 0, sx, h ] );
	else if ( sx < 0 ) out.push( [ w + sx, 0, w, h ] );
	if ( sy > 0 ) out.push( [ 0, 0, w, sy ] );
	else if ( sy < 0 ) out.push( [ 0, h + sy, w, h ] );
	return out;

}

// Clips, merges overlapping rectangles, collapses to one bounding rectangle beyond maxRects. Null when the total area
// exceeds fullK of the map (a full redraw is cheaper).
function mergeRects( rects, w, h, maxRects, fullK ) {

	let list = rects
		.map( ( r ) => [ Math.max( 0, Math.floor( r[ 0 ] ) ), Math.max( 0, Math.floor( r[ 1 ] ) ), Math.min( w, Math.ceil( r[ 2 ] ) ), Math.min( h, Math.ceil( r[ 3 ] ) ) ] )
		.filter( ( r ) => r[ 2 ] > r[ 0 ] && r[ 3 ] > r[ 1 ] );

	let merged = true;

	while ( merged ) {

		merged = false;

		outer: for ( let i = 0; i < list.length; i ++ ) {

			for ( let j = i + 1; j < list.length; j ++ ) {

				const a = list[ i ], b = list[ j ];

				if ( a[ 0 ] < b[ 2 ] && b[ 0 ] < a[ 2 ] && a[ 1 ] < b[ 3 ] && b[ 1 ] < a[ 3 ] ) {

					list[ i ] = [ Math.min( a[ 0 ], b[ 0 ] ), Math.min( a[ 1 ], b[ 1 ] ), Math.max( a[ 2 ], b[ 2 ] ), Math.max( a[ 3 ], b[ 3 ] ) ];
					list.splice( j, 1 );
					merged = true;
					break outer;

				}

			}

		}

	}

	if ( list.length > maxRects ) {

		const u = [ w, h, 0, 0 ];

		for ( const r of list ) {

			u[ 0 ] = Math.min( u[ 0 ], r[ 0 ] );
			u[ 1 ] = Math.min( u[ 1 ], r[ 1 ] );
			u[ 2 ] = Math.max( u[ 2 ], r[ 2 ] );
			u[ 3 ] = Math.max( u[ 3 ], r[ 3 ] );

		}

		list = [ u ];

	}

	let area = 0;
	for ( const r of list ) area += ( r[ 2 ] - r[ 0 ] ) * ( r[ 3 ] - r[ 1 ] );
	if ( area > fullK * w * h ) return null;
	return list;

}

// matrixWorld comparison against a Float64Array copy (a Float32Array copy would never compare equal for values such as
// 0.1 and keep static casters in the dynamic layer forever).
function matrixChanged( now, kept ) {

	for ( let i = 0; i < 16; i ++ ) if ( now[ i ] !== kept[ i ] ) return true;
	return false;

}

// Attached to the scene and visible up to the root.
function shown( o, scene ) {

	let x = o;

	while ( x ) {

		if ( ! x.visible ) return false;
		if ( x === scene ) return true;
		x = x.parent;

	}

	return false;

}

// Like shown(), ignoring the object's own visible flag (level-of-detail meshes toggle it themselves).
function shownAbove( o, scene ) {

	if ( o === scene ) return true;
	return !! o.parent && shown( o.parent, scene );

}

// Debug label for stats.diffWhy.
function label( o ) {

	if ( o.name ) return o.name;
	let x = o.parent;
	for ( let i = 0; x && i < 4; i ++, x = x.parent ) if ( x.name ) return o.type + '<' + x.name;
	return o.type;

}

// Geometry sharing the source's vertex attributes and index, with its own copies of per-instance attributes so a
// subset of instances can be drawn in a different order. Null for InstancedBufferGeometry or shared per-instance data.
function subsetGeometry( g, cap ) {

	if ( g.isInstancedBufferGeometry ) return null;

	const geo = new BufferGeometry();
	const extra = [];
	geo.index = g.index;

	for ( const name of Object.keys( g.attributes ) ) {

		const a = g.attributes[ name ];

		if ( ! a.isInstancedBufferAttribute ) {

			geo.setAttribute( name, a );
			continue;

		}

		if ( a.meshPerAttribute !== 1 || a.count < cap ) return null;
		const d = new InstancedBufferAttribute( new a.array.constructor( cap * a.itemSize ), a.itemSize, a.normalized, 1 );
		d.setUsage( DynamicDrawUsage );
		geo.setAttribute( name, d );
		extra.push( { src: a, dst: d } );

	}

	for ( const gr of g.groups ) geo.addGroup( gr.start, gr.count, gr.materialIndex );
	geo.setDrawRange( g.drawRange.start, g.drawRange.count );
	geo.boundingSphere = g.boundingSphere;
	geo.boundingBox = g.boundingBox;
	return { geo, extra };

}

// Frees a subsetGeometry() result without releasing the shared buffers.
function disposeSubset( geo, extra ) {

	const own = new Set( extra.map( ( x ) => x.dst ) );
	for ( const name of Object.keys( geo.attributes ) ) if ( ! own.has( geo.attributes[ name ] ) ) geo.deleteAttribute( name );
	geo.index = null;
	geo.dispose();

}

// Uploads only the first n instance matrices.
function uploadUsed( im, n ) {

	const a = im.instanceMatrix;
	a.clearUpdateRanges();
	if ( n <= 0 ) return;
	a.addUpdateRange( 0, Math.min( n, a.count ) * 16 );
	a.needsUpdate = true;

}

function copyExtra( extra, k, i ) {

	for ( const x of extra ) {

		const n = x.src.itemSize;
		const a = x.src.array, b = x.dst.array;
		for ( let j = 0; j < n; j ++ ) b[ k * n + j ] = a[ i * n + j ];

	}

}

class WebGLShadowCache {

	constructor( renderer, shadowMap, renderPass ) {

		this.renderer = renderer;
		this.shadowMap = shadowMap;
		this.renderPass = renderPass;

		this._enabled = false;

		// Draw only dynamic casters whose shadow can reach the view set by setView(), and restore only touched texels.
		this.contrib = false;
		// Partial static redraws (texel slides, changed casters). Off: every static redraw is full.
		this.diff = true;
		// Seconds a changed caster must stay unchanged before it returns to the static layer.
		this.quiet = 1.5;
		// Seconds between caster list scans (new and removed casters are noticed within this).
		this.scanInterval = 0.5;
		// Seconds after a pinned caster changed before the static layer is redrawn.
		this.pinDelay = 0.5;

		// Per-object hints, see the file header.
		this.layerOf = ( object ) => object.shadowLayer;
		this.cullPadOf = ( object ) => object.shadowCullPad;
		// Called with 'static', 'sway' or 'dynamic' when a layer starts drawing (cost accounting).
		this.onPhase = null;

		this.light = null;
		this.cacheS = null;
		this.cacheW = null;
		this.hasSway = false;
		this.tracks = new Map();
		this.staticDirty = true;
		this.swayDirty = true;
		this.staticDiff = false;
		this.pinAt = NaN;
		this.scanAt = - Infinity;
		this.now = 0;
		this.broken = false;
		this.nStatic = 0;
		this.nSway = 0;
		this.nDiff = 0;
		this.rateAt = 0;
		this.st = { staticPerSec: 0, staticTotal: 0, swayPerSec: 0, diffPerSec: 0, lastDiff: { rects: - 1, pct: 100, sx: 0, sy: 0 }, diffWhy: '', dynamic: 0, sway: 0, casters: 0, on: true, dynSkipped: 0, dynRectPct: 100 };

		this.planes = new Float32Array( 48 );
		this.planeSets = 0;
		this.light3 = new Vector3();
		this.floorY = 0;
		this.frustum = new Frustum();
		this.m4 = new Matrix4();
		this.vp = new Matrix4();
		this.v3 = new Vector3();
		this.v4 = new Vector4();
		this.rect = new Int32Array( 4 );
		this.rectPrev = new Int32Array( 4 );
		this.rectFull = true;
		this.rectPrevFull = true;
		this.scissor = null;
		this.scissorBox = new Int32Array( 4 );
		this.dynSig = 0;
		this.dynSigPrev = - 1;
		// Every visible caster classified dynamic (the originals, not subset meshes). Excluded from static draws.
		this.dynAll = [];
		this.exclude = new Set();

		this.baked = new Map();
		this.bakedVp = new Matrix4();
		this.bakedOk = false;
		this.diffRect = null;
		this.diffFirst = false;
		this.diffShift = [ 0, 0 ];
		this.diffFr = new Frustum();
		this.diffProj = new Matrix4();

		const tri = new BufferGeometry();
		tri.setAttribute( 'position', new BufferAttribute( new Float32Array( [ - 1, - 1, 0, 3, - 1, 0, - 1, 3, 0 ] ), 3 ) );

		this.restoreMesh = new Mesh( tri, new ShaderMaterial( {
			name: 'shadowCacheRestore',
			uniforms: { tCache: { value: null }, uShift: { value: new Vector2() } },
			// Vertices come from gl_VertexID: renderBufferDirect does not upload geometry, so reading `position` would get
			// a disabled attribute (0,0,0,1) and the triangle would collapse. `position` only supplies the vertex count.
			vertexShader: 'void main() { vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }',
			// Same texel (texelFetch), shifted by uShift; outside the old map writes the cleared value (colour 1, depth 1).
			fragmentShader: /* glsl */`
				#include <packing>
				uniform highp sampler2D tCache;
				uniform vec2 uShift;
				void main() {
					ivec2 p = ivec2( gl_FragCoord.xy ) - ivec2( uShift );
					ivec2 sz = textureSize( tCache, 0 );
					if ( p.x < 0 || p.y < 0 || p.x >= sz.x || p.y >= sz.y ) {
						gl_FragColor = vec4( 1.0 );
						gl_FragDepth = 1.0;
						return;
					}
					vec4 c = texelFetch( tCache, p, 0 );
					gl_FragColor = c;
					gl_FragDepth = unpackRGBAToDepth( c );
				}`,
			depthTest: true,
			depthFunc: AlwaysDepth,
			depthWrite: true,
			blending: NoBlending,
			side: DoubleSide,
			toneMapped: false,
			fog: false
		} ) );
		this.restoreMesh.frustumCulled = false;

	}

	get enabled() {

		return this._enabled;

	}

	set enabled( v ) {

		if ( v === this._enabled ) return;
		this._enabled = v;
		this.staticDirty = true;
		this.hasSway = false;

	}

	// 'full': redraw the static layer entirely next time. 'change': let the cache find what changed (texel slide,
	// changed casters) and redraw only that, falling back to full when it cannot. Use 'full' for changes the cache
	// cannot see (shader-side reveals, light direction).
	invalidate( kind = 'full' ) {

		if ( kind === 'full' ) this.staticDirty = true;
		else this.staticDiff = true;

	}

	invalidateSway() {

		this.swayDirty = true;

	}

	// View used by the contribution test: the camera frustum, plus the same frustum mirrored about the plane y = mirrorY
	// when mirrorY is a number (planar reflection camera). floorY: lowest height a shadow can land on.
	setView( camera, mirrorY, floorY ) {

		this.frustum.setFromProjectionMatrix( this.m4.multiplyMatrices( camera.projectionMatrix, camera.matrixWorldInverse ) );
		const P = this.planes;

		for ( let i = 0; i < 6; i ++ ) {

			const pl = this.frustum.planes[ i ];
			P[ i * 4 ] = pl.normal.x;
			P[ i * 4 + 1 ] = pl.normal.y;
			P[ i * 4 + 2 ] = pl.normal.z;
			P[ i * 4 + 3 ] = pl.constant;

			if ( typeof mirrorY === 'number' ) {

				P[ 24 + i * 4 ] = pl.normal.x;
				P[ 24 + i * 4 + 1 ] = - pl.normal.y;
				P[ 24 + i * 4 + 2 ] = pl.normal.z;
				P[ 24 + i * 4 + 3 ] = pl.constant + 2 * pl.normal.y * mirrorY;

			}

		}

		this.planeSets = typeof mirrorY === 'number' ? 2 : 1;
		this.floorY = floorY;

	}

	stats() {

		return this.st;

	}

	dispose() {

		if ( this.cacheS ) this.cacheS.dispose();
		if ( this.cacheW ) this.cacheW.dispose();
		this.cacheS = null;
		this.cacheW = null;
		this.restoreMesh.geometry.dispose();
		this.restoreMesh.material.dispose();
		for ( const t of this.tracks.values() ) this.dropSub( t );
		this.tracks.clear();
		this.baked.clear();
		this.bakedOk = false;
		this.staticDirty = true;

	}

	phase( p ) {

		if ( this.onPhase !== null ) this.onPhase( p );

	}

	// Returns false when the frame does not fit the cache (upstream path draws it).
	render( lights, scene, camera ) {

		const sm = this.shadowMap;
		const light = lights[ 0 ];
		const usable = ! this.broken && sm.type !== VSMShadowMap && lights.length === 1 && light.isDirectionalLight === true &&
			light.shadow !== undefined && light.shadow.getViewportCount() === 1 && light.shadow.camera.isOrthographicCamera === true;
		this.st.on = usable;

		if ( ! usable ) {

			this.staticDirty = true;
			return false;

		}

		if ( light !== this.light ) {

			this.light = light;
			this.staticDirty = true;
			this.bakedOk = false;
			this.hasSway = false;

		}

		this.now = performance.now() / 1000;
		if ( this.now - this.scanAt >= this.scanInterval ) this.scan( scene );

		const dyn = [];
		const sway = [];

		if ( this.contrib ) {

			this.light3.copy( light.target.position ).sub( light.position ).normalize();
			light.shadow.updateMatrices( light );
			const sc = light.shadow.camera;
			this.vp.multiplyMatrices( sc.projectionMatrix, sc.matrixWorldInverse );

		}

		const dynChanged = this.check( scene, dyn, sway );

		if ( ! Number.isNaN( this.pinAt ) && this.now - this.pinAt >= this.pinDelay ) {

			this.staticDiff = true;
			this.pinAt = NaN;

		}

		if ( sway.length && ! this.hasSway ) this.swayDirty = true;
		// The sway layer vanished but cacheW still holds it: rebuild from the static layer (partial redraw suffices).
		if ( ! sway.length && this.hasSway ) this.staticDiff = true;

		const map = light.shadow.map;
		const fresh = ! map || ! this.cacheS || this.cacheS.width !== map.width || this.cacheS.height !== map.height;
		const swayDue = this.swayDirty && sway.length > 0;

		if ( ! this.staticDirty && ! this.staticDiff && ! fresh && ! dynChanged && ! swayDue ) return true;

		try {

			const part = ! this.staticDirty && ! fresh && this.staticDiff && this.diff && this.drawStaticDiff( lights, scene, camera, this.dynAll, sway );

			if ( part || this.staticDirty || this.staticDiff || fresh ) {

				if ( ! part ) this.drawStatic( lights, scene, camera, this.dynAll, sway );
				this.drawSway( lights, scene, camera, sway, false );
				this.drawDyn( lights, scene, camera, dyn, null );

			} else if ( swayDue ) {

				this.drawSway( lights, scene, camera, sway, true );
				this.drawDyn( lights, scene, camera, dyn, null );

			} else {

				this.drawDyn( lights, scene, camera, dyn, this.hasSway ? this.cacheW : this.cacheS );

			}

		} catch ( e ) {

			this.broken = true;
			this.st.on = false;
			console.warn( 'THREE.WebGLShadowCache: disabled after an error, drawing shadows without the cache.', e );
			this.renderPass( lights, scene, camera, null );

		}

		if ( this.now - this.rateAt >= 1 ) {

			this.st.staticPerSec = this.nStatic;
			this.st.swayPerSec = this.nSway;
			this.st.diffPerSec = this.nDiff;
			this.nStatic = 0;
			this.nSway = 0;
			this.nDiff = 0;
			this.rateAt = this.now;

		}

		return true;

	}

	ensure( rt, map, name ) {

		if ( rt && rt.width === map.width && rt.height === map.height ) return rt;
		if ( rt ) rt.dispose();
		const out = new WebGLRenderTarget( map.width, map.height, { minFilter: NearestFilter, magFilter: NearestFilter, depthBuffer: false } );
		out.texture.name = name;
		const prev = this.renderer.getRenderTarget();
		this.renderer.setRenderTarget( out );
		this.renderer.setRenderTarget( prev );
		return out;

	}

	excludeOf( dyn, sway ) {

		const ex = this.exclude;
		ex.clear();
		for ( let i = 0; i < dyn.length; i ++ ) ex.add( dyn[ i ] );
		for ( let i = 0; i < sway.length; i ++ ) ex.add( sway[ i ] );
		return ex;

	}

	drawStatic( lights, scene, camera, dyn, sway ) {

		this.phase( 'static' );
		this.renderPass( lights, scene, camera, { clear: null, frustum: null, exclude: this.excludeOf( dyn, sway ), objects: null } );
		this.exclude.clear();
		const map = this.light.shadow.map;
		if ( ! map ) throw new Error( 'shadow map was not created' );
		this.cacheS = this.ensure( this.cacheS, map, 'shadowStaticCache' );
		this.copyColor( map, this.cacheS );
		this.staticDirty = false;
		this.staticDiff = false;
		this.nStatic ++;
		this.st.staticTotal ++;
		this.st.lastDiff.rects = - 1;
		this.bake();

	}

	// Partial static redraw. Returns false (having drawn nothing) when it cannot be done exactly.
	//  1. The shadow camera must be the baked one slid by whole texels (vpShift).
	//  2. Dirty rectangles: the uncovered strips, plus old and new rectangles of every static caster that differs from
	//     its baked state (moved, shown, hidden, version, count, geometry, layer change, new, removed). A changed caster
	//     with unknown bounds refuses.
	//  3. The cache is restored slid into the map (first clear), then per rectangle the full projection is kept (the
	//     raster matches a full redraw texel for texel), the scissor limits writes to the rectangle and the culling
	//     frustum is narrowed to the rectangle plus one texel.
	drawStaticDiff( lights, scene, camera, dyn, sway ) {

		const shadow = this.light.shadow;
		const map = shadow.map;
		const sc = shadow.camera;
		const no = ( why ) => {

			this.st.diffWhy = why;
			return false;

		};

		if ( ! map || ! this.cacheS || ! this.bakedOk || sc.view || sc.zoom !== 1 ) return no( 'setup' );
		shadow.updateMatrices( this.light );
		this.vp.multiplyMatrices( sc.projectionMatrix, sc.matrixWorldInverse );
		const W = map.width, H = map.height;
		const shift = vpShift( this.bakedVp.elements, this.vp.elements, W, H );
		if ( ! shift ) return no( 'shift' );

		const rects = shift[ 0 ] || shift[ 1 ] ? shiftStrips( shift[ 0 ], shift[ 1 ], W, H ) : [];
		const cur = new Set();
		const s = this.v4;

		for ( const [ o, t ] of this.tracks ) {

			if ( ! t.vis || t.dyn || t.sway ) continue;
			cur.add( o );
			const b = this.baked.get( o );
			if ( b && b.ver === t.ver && b.count === t.count && b.geo === t.geo && ! matrixChanged( o.matrixWorld.elements, b.m ) ) continue;
			if ( b && ! this.pushRect( b.s[ 0 ], b.s[ 1 ], b.s[ 2 ], b.s[ 3 ], rects ) ) return no( 'sphere:' + label( o ) );
			if ( ! this.sphereOf( o, t, s ) || ! this.pushRect( s.x, s.y, s.z, s.w, rects ) ) return no( 'sphere:' + label( o ) );

		}

		for ( const [ o, b ] of this.baked ) if ( ! cur.has( o ) && ! this.pushRect( b.s[ 0 ], b.s[ 1 ], b.s[ 2 ], b.s[ 3 ], rects ) ) return no( 'sphere:' + label( o ) );

		const list = mergeRects( rects, W, H, DIFF_MAX_RECTS, DIFF_FULL_K );
		if ( ! list ) return no( 'area' );

		const r = this.renderer;
		const l0 = sc.left, r0 = sc.right, t0 = sc.top, b0 = sc.bottom;
		this.diffShift = shift;
		this.diffFirst = true;
		this.phase( 'static' );
		const pass = { clear: () => this.diffClear( camera ), frustum: null, exclude: this.excludeOf( dyn, sway ), objects: null };

		try {

			if ( ! list.length ) {

				// Nothing slid or changed (e.g. only the sway layer vanished): just restore the cache into the map.
				this.diffRect = null;
				pass.objects = [];
				this.renderPass( lights, scene, camera, pass );
				pass.objects = null;

			}

			const kx = ( r0 - l0 ) / W, ky = ( t0 - b0 ) / H;

			for ( const rc of list ) {

				this.diffRect = rc;
				this.diffProj.makeOrthographic( l0 + kx * ( rc[ 0 ] - 1 ), l0 + kx * ( rc[ 2 ] + 1 ), b0 + ky * ( rc[ 3 ] + 1 ), b0 + ky * ( rc[ 1 ] - 1 ), sc.near, sc.far );
				this.diffFr.setFromProjectionMatrix( this.diffProj.multiply( sc.matrixWorldInverse ) );
				pass.frustum = this.diffFr;

				try {

					this.renderPass( lights, scene, camera, pass );

				} finally {

					r.state.setScissorTest( false );

				}

			}

		} finally {

			this.diffRect = null;
			this.exclude.clear();

		}

		this.copyColor( map, this.cacheS );
		this.staticDirty = false;
		this.staticDiff = false;
		this.nStatic ++;
		this.nDiff ++;
		this.st.staticTotal ++;
		let area = 0;
		for ( const rc of list ) area += ( rc[ 2 ] - rc[ 0 ] ) * ( rc[ 3 ] - rc[ 1 ] );
		this.st.lastDiff = { rects: list.length, pct: Math.round( ( 1000 * area ) / ( W * H ) ) / 10, sx: shift[ 0 ], sy: shift[ 1 ] };
		this.bake();
		return true;

	}

	// Clear hook of a partial redraw: the first call restores cacheS slid into the whole map, every call then clears the
	// current rectangle under the scissor and leaves the scissor on so the casters only write inside it.
	diffClear( camera ) {

		const r = this.renderer;

		if ( this.diffFirst ) {

			this.diffFirst = false;
			if ( this.cacheS ) this.restore( this.cacheS, camera, this.diffShift );

		}

		const rc = this.diffRect;
		if ( ! rc ) return;
		const st = r.state;
		st.buffers.color.setMask( true );
		st.buffers.depth.setMask( true );
		st.setScissorTest( true );
		st.scissor( this.v4.set( rc[ 0 ], rc[ 1 ], rc[ 2 ] - rc[ 0 ], rc[ 3 ] - rc[ 1 ] ) );
		r.clear();

	}

	// Records the state of every static caster just baked (the reference of the next partial redraw) and the camera.
	bake() {

		const seen = new Set();
		const s = this.v4;

		for ( const [ o, t ] of this.tracks ) {

			if ( ! t.vis || t.dyn || t.sway ) continue;
			seen.add( o );
			let b = this.baked.get( o );

			if ( ! b ) {

				b = { m: new Float64Array( 16 ), ver: 0, count: 0, geo: null, s: new Float32Array( 4 ) };
				this.baked.set( o, b );

			}

			b.m.set( o.matrixWorld.elements );
			b.ver = t.ver;
			b.count = t.count;
			b.geo = t.geo;
			if ( this.sphereOf( o, t, s ) ) b.s.set( [ s.x, s.y, s.z, s.w ] );
			else b.s[ 3 ] = - 1;

		}

		for ( const o of [ ...this.baked.keys() ] ) if ( ! seen.has( o ) ) this.baked.delete( o );
		const sc = this.light.shadow.camera;
		this.bakedVp.multiplyMatrices( sc.projectionMatrix, sc.matrixWorldInverse );
		this.bakedOk = true;

	}

	// World bounding sphere (padded) of everything the caster may draw into the map. False when unknown.
	sphereOf( o, t, out ) {

		const im = o;

		if ( t.lod && im.isInstancedMesh && im.boundingSphere ) {

			const bs = im.boundingSphere;
			this.v3.copy( bs.center ).applyMatrix4( o.matrixWorld );
			out.set( this.v3.x, this.v3.y, this.v3.z, bs.radius * o.matrixWorld.getMaxScaleOnAxis() * BAKE_PAD_K + BAKE_PAD_M );
			return true;

		}

		if ( im.isInstancedMesh ) {

			if ( im.count === 0 ) {

				out.set( 0, 0, 0, EMPTY_R );
				return true;

			}

			if ( ! this.instSphere( im, t ) ) return false;
			const bs = t.bs;
			out.set( bs[ 0 ], bs[ 1 ], bs[ 2 ], bs[ 3 ] * BAKE_PAD_K + BAKE_PAD_M );
			return true;

		}

		const g = o.geometry;
		const skin = o.isSkinnedMesh === true;
		if ( ! g || ( ! o.frustumCulled && ! skin ) || g.isInstancedBufferGeometry ) return false;
		if ( ! g.boundingSphere ) g.computeBoundingSphere();
		const gs = g.boundingSphere;
		if ( ! gs || ! Number.isFinite( gs.radius ) ) return false;
		this.v3.copy( gs.center ).applyMatrix4( o.matrixWorld );
		const k = skin ? SKIN_PAD_K : BAKE_PAD_K;
		const m = skin ? SKIN_PAD_M : BAKE_PAD_M;
		out.set( this.v3.x, this.v3.y, this.v3.z, gs.radius * o.matrixWorld.getMaxScaleOnAxis() * k + m );
		return true;

	}

	// Sphere to map rectangle (texels) under the current shadow camera (this.vp). EMPTY_R adds nothing; other negative
	// radii (unknown) return false.
	pushRect( cx, cy, cz, r, rects ) {

		if ( r === EMPTY_R ) return true;
		if ( ! ( r >= 0 ) ) return false;
		const e = this.vp.elements;
		const w = this.light.shadow.mapSize.x, h = this.light.shadow.mapSize.y;
		const nx = e[ 0 ] * cx + e[ 4 ] * cy + e[ 8 ] * cz + e[ 12 ];
		const ny = e[ 1 ] * cx + e[ 5 ] * cy + e[ 9 ] * cz + e[ 13 ];
		const rx = r * Math.hypot( e[ 0 ], e[ 4 ], e[ 8 ] );
		const ry = r * Math.hypot( e[ 1 ], e[ 5 ], e[ 9 ] );
		const x0 = Math.floor( ( ( nx - rx ) * 0.5 + 0.5 ) * w ) - RECT_PAD;
		const x1 = Math.ceil( ( ( nx + rx ) * 0.5 + 0.5 ) * w ) + RECT_PAD;
		const y0 = Math.floor( ( ( ny - ry ) * 0.5 + 0.5 ) * h ) - RECT_PAD;
		const y1 = Math.ceil( ( ( ny + ry ) * 0.5 + 0.5 ) * h ) + RECT_PAD;
		if ( ! ( x0 <= x1 && y0 <= y1 ) ) return false;
		rects.push( [ x0, y0, x1, y1 ] );
		return true;

	}

	drawSway( lights, scene, camera, sway, fromCache ) {

		this.swayDirty = false;

		if ( ! sway.length ) {

			this.hasSway = false;
			return;

		}

		this.phase( 'sway' );
		this.drawLayer( lights, scene, camera, sway, fromCache ? this.cacheS : null );
		this.phase( 'static' );
		const map = this.light.shadow.map;
		if ( ! map ) throw new Error( 'shadow map was not created' );
		this.cacheW = this.ensure( this.cacheW, map, 'shadowSwayCache' );
		this.copyColor( map, this.cacheW );
		this.hasSway = true;
		this.nSway ++;

	}

	// Draws only `objs` into the map, over the restored cache `from`, or over whatever the previous layer left (null).
	drawLayer( lights, scene, camera, objs, from ) {

		this.renderPass( lights, scene, camera, { clear: () => {

			if ( from ) this.restore( from, camera );

		}, frustum: null, exclude: null, objects: objs } );

	}

	drawDyn( lights, scene, camera, dyn, from ) {

		const w = this.light.shadow.mapSize.x, h = this.light.shadow.mapSize.y;
		this.scissor = null;
		this.st.dynRectPct = 100;

		if ( from && this.contrib && ! this.rectFull && ! this.rectPrevFull ) {

			const b = this.scissorBox;
			const some = this.rect[ 0 ] <= this.rect[ 2 ];
			const prev = this.rectPrev[ 0 ] <= this.rectPrev[ 2 ];
			b[ 0 ] = Math.max( 0, Math.min( some ? this.rect[ 0 ] : w, prev ? this.rectPrev[ 0 ] : w ) );
			b[ 1 ] = Math.max( 0, Math.min( some ? this.rect[ 1 ] : h, prev ? this.rectPrev[ 1 ] : h ) );
			b[ 2 ] = Math.min( w, Math.max( some ? this.rect[ 2 ] : 0, prev ? this.rectPrev[ 2 ] : 0 ) );
			b[ 3 ] = Math.min( h, Math.max( some ? this.rect[ 3 ] : 0, prev ? this.rectPrev[ 3 ] : 0 ) );
			const area = Math.max( 0, b[ 2 ] - b[ 0 ] ) * Math.max( 0, b[ 3 ] - b[ 1 ] );

			if ( area <= RECT_FULL_K * w * h ) {

				this.scissor = b;
				this.st.dynRectPct = Math.round( ( 1000 * area ) / ( w * h ) ) / 10;

			}

		}

		if ( dyn.length || from ) {

			this.phase( 'dynamic' );

			try {

				this.drawLayer( lights, scene, camera, dyn, from );

			} finally {

				this.scissor = null;
				this.phase( 'static' );

			}

		}

		this.rectPrev.set( this.rect );
		this.rectPrevFull = this.contrib ? this.rectFull : true;
		this.dynSigPrev = this.dynSig;

	}

	// Colour-only GPU copy (blitFramebuffer) of a freshly drawn map into a cache target.
	copyColor( src, dst ) {

		const r = this.renderer;
		const gl = r.getContext();
		const fs = r.properties.get( src ).__webglFramebuffer;
		const fd = r.properties.get( dst ).__webglFramebuffer;
		if ( ! fs || ! fd || typeof gl.blitFramebuffer !== 'function' ) throw new Error( 'framebuffer blit unavailable' );
		r.state.buffers.color.setMask( true );
		r.state.bindFramebuffer( gl.DRAW_FRAMEBUFFER, fd );
		gl.bindFramebuffer( gl.READ_FRAMEBUFFER, fs );
		gl.blitFramebuffer( 0, 0, src.width, src.height, 0, 0, dst.width, dst.height, gl.COLOR_BUFFER_BIT, gl.NEAREST );
		gl.bindFramebuffer( gl.READ_FRAMEBUFFER, null );

	}

	// Writes a cache back into the bound map (colour as is, depth unpacked from it), optionally under this.scissor.
	restore( from, camera, shift ) {

		const m = this.restoreMesh;
		m.material.uniforms.tCache.value = from.texture;
		m.material.uniforms.uShift.value.set( shift ? shift[ 0 ] : 0, shift ? shift[ 1 ] : 0 );
		m.material.uniformsNeedUpdate = true;
		const sc = this.scissor;

		if ( ! sc ) {

			this.renderer.renderBufferDirect( camera, null, m.geometry, m.material, m, null );
			return;

		}

		if ( sc[ 2 ] <= sc[ 0 ] || sc[ 3 ] <= sc[ 1 ] ) return;
		const st = this.renderer.state;
		st.setScissorTest( true );
		st.scissor( this.v4.set( sc[ 0 ], sc[ 1 ], sc[ 2 ] - sc[ 0 ], sc[ 3 ] - sc[ 1 ] ) );

		try {

			this.renderer.renderBufferDirect( camera, null, m.geometry, m.material, m, null );

		} finally {

			st.setScissorTest( false );

		}

	}

	// Bounding sphere of all instances (instance matrices change without three updating boundingSphere).
	instSphere( im, t ) {

		if ( ! im.frustumCulled || im.count > MAX_BOUND_INST ) return false;
		const ver = im.instanceMatrix.version;
		if ( t.bs && t.bsVer === ver && t.bsCount === im.count ) return t.bs[ 3 ] >= 0;
		if ( ! t.bs ) t.bs = new Float32Array( 4 );
		const bs = t.bs;
		t.bsVer = ver;
		t.bsCount = im.count;
		const g = im.geometry;
		if ( ! g.boundingSphere ) g.computeBoundingSphere();
		const gs = g.boundingSphere;
		bs[ 3 ] = - 1;
		if ( ! gs || im.count === 0 ) return false;
		let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = - Infinity, y1 = - Infinity, z1 = - Infinity, rm = 0;
		const arr = im.instanceMatrix.array;

		for ( let i = 0; i < im.count; i ++ ) {

			this.m4.fromArray( arr, i * 16 ).premultiply( im.matrixWorld );
			this.v3.copy( gs.center ).applyMatrix4( this.m4 );
			const r = gs.radius * this.m4.getMaxScaleOnAxis();
			if ( r > rm ) rm = r;
			if ( this.v3.x < x0 ) x0 = this.v3.x;
			if ( this.v3.y < y0 ) y0 = this.v3.y;
			if ( this.v3.z < z0 ) z0 = this.v3.z;
			if ( this.v3.x > x1 ) x1 = this.v3.x;
			if ( this.v3.y > y1 ) y1 = this.v3.y;
			if ( this.v3.z > z1 ) z1 = this.v3.z;

		}

		bs[ 0 ] = ( x0 + x1 ) / 2;
		bs[ 1 ] = ( y0 + y1 ) / 2;
		bs[ 2 ] = ( z0 + z1 ) / 2;
		bs[ 3 ] = Math.hypot( x1 - x0, y1 - y0, z1 - z0 ) / 2 + rm;
		return Number.isFinite( bs[ 3 ] );

	}

	// Can this dynamic caster's shadow reach the view? Grows this.rect when it can. Unknown bounds: true, full rect.
	contributes( o, t ) {

		let cx, cy, cz, r;

		if ( o.isInstancedMesh ) {

			if ( ! this.instSphere( o, t ) ) {

				this.rectFull = true;
				return true;

			}

			const bs = t.bs;
			cx = bs[ 0 ]; cy = bs[ 1 ]; cz = bs[ 2 ]; r = bs[ 3 ];

		} else {

			const g = o.geometry;

			if ( ! g || ! o.frustumCulled || g.isInstancedBufferGeometry ) {

				this.rectFull = true;
				return true;

			}

			if ( ! g.boundingSphere ) g.computeBoundingSphere();
			const gs = g.boundingSphere;

			if ( ! gs ) {

				this.rectFull = true;
				return true;

			}

			this.v3.copy( gs.center ).applyMatrix4( o.matrixWorld );
			cx = this.v3.x; cy = this.v3.y; cz = this.v3.z;
			r = gs.radius * o.matrixWorld.getMaxScaleOnAxis();

		}

		r = r * 1.15 + 0.3;
		if ( ! this.reaches( cx, cy, cz, r ) ) return false;
		this.addRect( cx, cy, cz, r );
		return true;

	}

	// The sphere swept along the light direction down to floorY intersects one of the view frusta (conservative).
	reaches( cx, cy, cz, r ) {

		const L = this.light3;
		if ( L.y > - 0.02 ) return true;
		const len = Math.max( 0, ( cy + r - this.floorY ) / - L.y );
		const ex = cx + L.x * len, ey = cy + L.y * len, ez = cz + L.z * len;
		const P = this.planes;

		for ( let s = 0; s < this.planeSets; s ++ ) {

			let inside = true;

			for ( let k = s * 24; k < s * 24 + 24; k += 4 ) {

				if ( P[ k ] * cx + P[ k + 1 ] * cy + P[ k + 2 ] * cz + P[ k + 3 ] < - r && P[ k ] * ex + P[ k + 1 ] * ey + P[ k + 2 ] * ez + P[ k + 3 ] < - r ) {

					inside = false;
					break;

				}

			}

			if ( inside ) return true;

		}

		return false;

	}

	addRect( cx, cy, cz, r ) {

		if ( this.rectFull ) return;
		const e = this.vp.elements;
		const w = this.light.shadow.mapSize.x, h = this.light.shadow.mapSize.y;
		const nx = e[ 0 ] * cx + e[ 4 ] * cy + e[ 8 ] * cz + e[ 12 ];
		const ny = e[ 1 ] * cx + e[ 5 ] * cy + e[ 9 ] * cz + e[ 13 ];
		const rx = r * Math.hypot( e[ 0 ], e[ 4 ], e[ 8 ] );
		const ry = r * Math.hypot( e[ 1 ], e[ 5 ], e[ 9 ] );
		const x0 = Math.floor( ( ( nx - rx ) * 0.5 + 0.5 ) * w ) - RECT_PAD;
		const x1 = Math.ceil( ( ( nx + rx ) * 0.5 + 0.5 ) * w ) + RECT_PAD;
		const y0 = Math.floor( ( ( ny - ry ) * 0.5 + 0.5 ) * h ) - RECT_PAD;
		const y1 = Math.ceil( ( ( ny + ry ) * 0.5 + 0.5 ) * h ) + RECT_PAD;

		if ( ! ( x0 <= x1 && y0 <= y1 ) ) {

			this.rectFull = true;
			return;

		}

		if ( x0 < this.rect[ 0 ] ) this.rect[ 0 ] = x0;
		if ( y0 < this.rect[ 1 ] ) this.rect[ 1 ] = y0;
		if ( x1 > this.rect[ 2 ] ) this.rect[ 2 ] = x1;
		if ( y1 > this.rect[ 3 ] ) this.rect[ 3 ] = y1;

	}

	// Instanced dynamic caster: a side mesh holding only the instances whose shadow reaches the view. Returns the object
	// to draw (the mesh itself when all reach, null when none). Falls back to the per-object test when the instances
	// are not world positions (no cullPadOf value and frustumCulled off), too many, or have shared per-instance data.
	subset( im, t ) {

		const cp = this.cullPadOf( im );
		const pad = typeof cp === 'number' ? cp : im.frustumCulled ? 0 : - 1;
		const g = im.geometry;
		if ( pad < 0 || im.count > MAX_BOUND_INST || t.sub === false || g.isInstancedBufferGeometry ) return this.contributes( im, t ) ? im : null;
		if ( ! g.boundingSphere ) g.computeBoundingSphere();
		const gs = g.boundingSphere;
		if ( ! gs ) return this.contributes( im, t ) ? im : null;
		let sub = t.sub;

		if ( ! sub || sub.srcGeo !== g ) {

			if ( sub ) this.dropSub( t );
			const cap = im.instanceMatrix.count;
			const hasOwn = Object.values( g.attributes ).some( ( a ) => a.isInstancedBufferAttribute );
			const sg = hasOwn ? subsetGeometry( g, cap ) : null;

			if ( hasOwn && ! sg ) {

				t.sub = false;
				return this.contributes( im, t ) ? im : null;

			}

			const mesh = new InstancedMesh( sg ? sg.geo : g, im.material, cap );
			mesh.instanceMatrix.setUsage( DynamicDrawUsage );
			mesh.frustumCulled = false;
			mesh.castShadow = true;
			mesh.matrixAutoUpdate = false;
			mesh.name = im.name + ':shadow-subset';
			sub = t.sub = { mesh, geo: sg ? sg.geo : null, extra: sg ? sg.extra : null, srcGeo: g };

		}

		const arr = im.instanceMatrix.array;
		const out = sub.mesh.instanceMatrix.array;
		let n = 0;

		for ( let i = 0; i < im.count; i ++ ) {

			this.m4.fromArray( arr, i * 16 ).premultiply( im.matrixWorld );
			this.v3.copy( gs.center ).applyMatrix4( this.m4 );
			const r = ( gs.radius * this.m4.getMaxScaleOnAxis() + pad ) * 1.15 + 0.3;
			if ( ! this.reaches( this.v3.x, this.v3.y, this.v3.z, r ) ) continue;
			this.addRect( this.v3.x, this.v3.y, this.v3.z, r );
			const a = i * 16, b = n * 16;
			for ( let j = 0; j < 16; j ++ ) out[ b + j ] = arr[ a + j ];
			if ( sub.extra ) copyExtra( sub.extra, n, i );
			n ++;

		}

		if ( n === 0 ) return null;
		if ( n === im.count ) return im;
		const m = sub.mesh;
		m.count = n;
		uploadUsed( m, n );
		if ( sub.extra ) for ( const x of sub.extra ) x.dst.needsUpdate = true;
		m.material = im.material;
		m.customDepthMaterial = im.customDepthMaterial;
		m.layers.mask = im.layers.mask;
		m.matrixWorld.copy( im.matrixWorld );
		return m;

	}

	dropSub( t ) {

		const sub = t.sub;
		if ( ! sub ) return;
		sub.mesh.dispose();
		if ( sub.geo && sub.extra ) disposeSubset( sub.geo, sub.extra );
		t.sub = null;

	}

	// Caster list refresh (every scanInterval seconds). New casters start static; removed static casters dirty the
	// static layer. Layer hints are inherited while descending. Invisible branches are walked too.
	scan( scene ) {

		this.scanAt = this.now;
		const seen = new Set();

		const visit = ( o, pinUp, swayUp ) => {

			const layer = this.layerOf( o );
			const sway = swayUp || layer === 'sway';
			const pin = pinUp || sway || layer === 'static' || layer === 'lod';

			if ( o.castShadow && ( o.isMesh || o.isLine || o.isPoints ) ) {

				seen.add( o );
				const t = this.tracks.get( o );

				if ( t ) {

					if ( t.sway !== sway && t.vis ) this.staticDirty = true;
					t.pin = pin;
					t.sway = sway;
					t.always = layer === 'dynamic';

				} else {

					const lod = layer === 'lod';
					const vis = lod ? shownAbove( o, scene ) : shown( o, scene );
					this.tracks.set( o, {
						m: Float64Array.from( o.matrixWorld.elements ),
						ver: o.isInstancedMesh ? o.instanceMatrix.version : 0,
						count: o.isInstancedMesh ? o.count : 1,
						geo: o.geometry || null,
						vis,
						dyn: false,
						quiet: this.now,
						pin,
						sway,
						lod,
						always: layer === 'dynamic',
						bs: null,
						bsVer: - 1,
						bsCount: - 1,
						sub: null
					} );

					if ( vis ) {

						if ( sway ) this.swayDirty = true;
						else this.staticDiff = true;

					}

				}

			}

			const ch = o.children;
			for ( let i = 0; i < ch.length; i ++ ) visit( ch[ i ], pin, sway );

		};

		visit( scene, false, false );

		for ( const [ o, t ] of this.tracks ) {

			if ( seen.has( o ) ) continue;

			if ( ! t.dyn && t.vis ) {

				if ( t.sway ) this.swayDirty = true;
				else this.staticDiff = true;

			}

			this.dropSub( t );
			this.tracks.delete( o );

		}

		this.st.casters = this.tracks.size;

	}

	// What changed since the last update. Fills dyn (to draw this time) and sway (visible sway casters); returns
	// whether any dynamic caster changed.
	check( scene, dyn, sway ) {

		let changed = false, skipped = 0, sig = 0;
		const w = this.light.shadow.mapSize.x;
		this.rect[ 0 ] = w;
		this.rect[ 1 ] = this.light.shadow.mapSize.y;
		this.rect[ 2 ] = - 1;
		this.rect[ 3 ] = - 1;
		this.rectFull = ! this.contrib;
		this.dynAll.length = 0;

		for ( const [ o, t ] of this.tracks ) {

			if ( t.lod && ! t.sway ) {

				// Level-of-detail meshes: only ancestor visibility and matrixWorld count as changes.
				const va = shownAbove( o, scene );
				const e = o.matrixWorld.elements;

				if ( va !== t.vis || ( va && matrixChanged( e, t.m ) ) ) {

					t.vis = va;
					t.m.set( e );
					this.staticDiff = true;

				}

				if ( t.dyn ) {

					t.dyn = false;
					this.staticDiff = true;

				}

				continue;

			}

			const vis = shown( o, scene );
			const ver = o.isInstancedMesh ? o.instanceMatrix.version : 0;
			const count = o.isInstancedMesh ? o.count : 1;
			const geo = o.geometry || null;
			const e = o.matrixWorld.elements;
			let moved = vis !== t.vis;

			// Skinned meshes (and 'dynamic' casters) always count as moving: their pose changes without any change visible here.
			if ( vis && ! moved ) moved = ver !== t.ver || count !== t.count || geo !== t.geo || matrixChanged( e, t.m ) || o.isSkinnedMesh === true || t.always;

			if ( moved ) {

				t.vis = vis;
				t.ver = ver;
				t.count = count;
				t.geo = geo;
				t.m.set( e );

			}

			if ( t.pin ) {

				if ( t.dyn ) {

					t.dyn = false;
					this.staticDiff = true;

				}

				if ( moved && ! t.sway && Number.isNaN( this.pinAt ) ) this.pinAt = this.now;
				if ( t.sway && vis ) sway.push( o );
				continue;

			}

			if ( moved ) {

				t.quiet = this.now;

				if ( ! t.dyn ) {

					t.dyn = true;
					this.staticDiff = true;

				}

			} else if ( t.dyn && this.now - t.quiet > this.quiet ) {

				t.dyn = false;
				this.staticDiff = true;

			}

			if ( t.dyn && vis ) {

				this.dynAll.push( o );
				let draw = o;
				if ( this.contrib ) draw = o.isInstancedMesh ? this.subset( o, t ) : this.contributes( o, t ) ? o : null;

				if ( ! draw ) {

					skipped ++;
					continue;

				}

				dyn.push( draw );
				sig += o.id * 31 + ( draw.count | 0 );
				if ( moved ) changed = true;

			} else if ( moved && ! this.contrib ) changed = true;

		}

		this.dynSig = sig * 4096 + dyn.length;
		if ( this.contrib && this.dynSig !== this.dynSigPrev ) changed = true;
		this.st.dynSkipped = skipped;
		this.st.dynamic = dyn.length;
		this.st.sway = sway.length;
		return changed;

	}

}

export { WebGLShadowCache, vpShift, shiftStrips, mergeRects, matrixChanged };
