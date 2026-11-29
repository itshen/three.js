import { DynamicDrawUsage, WebGLCoordinateSystem } from '../../constants.js';
import { BufferGeometry } from '../../core/BufferGeometry.js';
import { InstancedBufferAttribute } from '../../core/InstancedBufferAttribute.js';
import { Frustum } from '../../math/Frustum.js';
import { Matrix4 } from '../../math/Matrix4.js';

// YEOU: per-instance frustum culling for InstancedMesh camera draws (renderer.yeou.instanceCull).
//
// Upstream culls an InstancedMesh only as a whole, by the sphere around all instances, so a batch spread over a large
// scene draws every instance as soon as one of them is on screen. For each camera draw this keeps, per mesh and camera,
// a compacted copy of the visible instances (matrix, color and per-instance geometry attributes, in their original
// order) in separate GPU buffers and draws only those. The source attributes are never written, so shadow maps (which
// draw through renderBufferDirect with a null scene and are not culled here) and anything that watches attribute
// versions see the same data as upstream.
//
// A mesh is handled when all of these hold: instanceCull is not false; frustumCulled is true, or instanceCull is true
// (instances move on their own and the matrices are their real placement); count >= minCount; no morphTexture; the
// geometry is not an InstancedBufferGeometry and every instanced geometry attribute is a plain
// InstancedBufferAttribute with meshPerAttribute 1; live code of the program does not read gl_InstanceID (reordering
// would change what the shader sees; see reachesInstanceID). Anything else draws as upstream.
//
// Instance spheres are the geometry bounding sphere moved by the instance and object matrices, with the radius scaled
// by ( 1 + margin ) and grown by padding + object.instanceCullPad, so shader displacement (wind sway) inside that
// margin never pops at the screen edge. A view is reused while the camera pose is the same; projection offsets in
// elements 8 and 9 (sub-pixel jitter for temporal AA) up to JITTER_EPS count as the same pose.

const MAX_VIEWS = 4;
const JITTER_EPS = 0.004;

const _frustum = /*@__PURE__*/ new Frustum();
const _projScreen = /*@__PURE__*/ new Matrix4();
const _m = /*@__PURE__*/ new Matrix4();

function samePose( camera, view ) {

	const w = camera.matrixWorld.elements;
	const p = camera.projectionMatrix.elements;
	const w0 = view.world;
	const p0 = view.proj;

	for ( let i = 0; i < 16; i ++ ) {

		if ( Math.abs( w[ i ] - w0[ i ] ) > 1e-5 ) return false;
		if ( Math.abs( p[ i ] - p0[ i ] ) > ( i === 8 || i === 9 ? JITTER_EPS : 1e-6 ) ) return false;

	}

	return true;

}

// Whether live code in a GLSL source reaches gl_InstanceID. Built-in chunks mention it in code the preprocessor drops
// (morphinstance_vertex under #ifdef USE_INSTANCING_MORPH is in every built-in material), so a plain text search
// would turn culling off for nearly every mesh. #ifdef / #ifndef branches are resolved against the source's own
// #define lines; any other #if / #elif counts as live, so an unclear source keeps the mesh drawn as upstream.
function reachesInstanceID( src ) {

	if ( src.includes( 'gl_InstanceID' ) === false ) return false;

	const code = src.replace( /\/\*[\s\S]*?\*\//g, '' ).replace( /\/\/.*$/gm, '' );
	const defined = new Set();
	const reDefine = /^[ \t]*#[ \t]*define[ \t]+(\w+)/gm;
	let m;

	while ( ( m = reDefine.exec( code ) ) !== null ) defined.add( m[ 1 ] );

	// each entry: liveness outside the block, and for #ifdef / #ifndef the branch condition (null when unknown)
	const stack = [];
	let live = true;

	for ( const line of code.split( '\n' ) ) {

		const d = /^[ \t]*#[ \t]*(\w+)[ \t]*(\w*)/.exec( line );

		if ( d === null ) {

			if ( live && line.includes( 'gl_InstanceID' ) ) return true;
			continue;

		}

		const directive = d[ 1 ];

		if ( directive === 'ifdef' || directive === 'ifndef' ) {

			const cond = ( directive === 'ifdef' ) === defined.has( d[ 2 ] );
			stack.push( { outer: live, cond } );
			live = live && cond;

		} else if ( directive === 'if' ) {

			stack.push( { outer: live, cond: null } );

		} else if ( directive === 'elif' ) {

			const top = stack[ stack.length - 1 ];
			if ( top === undefined ) return true;
			top.cond = null;
			live = top.outer;

		} else if ( directive === 'else' ) {

			const top = stack[ stack.length - 1 ];
			if ( top === undefined ) return true;
			live = top.outer && ( top.cond === null || top.cond === false );

		} else if ( directive === 'endif' ) {

			const top = stack.pop();
			if ( top === undefined ) return true;
			live = top.outer;

		} else if ( live && line.includes( 'gl_InstanceID' ) ) {

			// a macro body (#define IID gl_InstanceID) may be expanded anywhere
			return true;

		}

	}

	return false;

}

function WebGLInstanceCull( gl, attributes, bindingStates, properties ) {

	const states = new WeakMap();
	const programID = new WeakMap();
	const planes = new Float64Array( 24 );

	// Number of instance sphere tests and compactions since the last reset (for tests and profiling).
	const stats = { tests: 0, writes: 0 };

	function usesInstanceID( program ) {

		let v = programID.get( program );

		if ( v === undefined ) {

			v = reachesInstanceID( gl.getShaderSource( program.vertexShader ) || '' );
			programID.set( program, v );

		}

		return v;

	}

	// Instanced geometry attributes that must move with the matrices, or null when the geometry cannot be handled.
	function extrasOf( geometry, n ) {

		if ( geometry.isInstancedBufferGeometry === true ) return null;

		const out = [];

		for ( const name in geometry.attributes ) {

			const a = geometry.attributes[ name ];

			if ( a.isInstancedBufferAttribute !== true && a.isInterleavedBufferAttribute !== true ) continue;
			if ( a.isInterleavedBufferAttribute === true ) {

				if ( a.data.isInstancedInterleavedBuffer === true ) return null;
				continue;

			}

			if ( a.meshPerAttribute !== 1 || a.count < n ) return null;
			out.push( { name, src: a } );

		}

		return out;

	}

	function eligible( object, geometry, options ) {

		if ( object.instanceCull === false ) return false;
		if ( object.frustumCulled !== true && object.instanceCull !== true ) return false;
		if ( object.morphTexture !== null && object.morphTexture !== undefined ) return false;
		if ( Math.min( object.count, object.instanceMatrix.count ) < options.instanceCullMin ) return false;
		if ( geometry.attributes.position === undefined ) return false;

		return true;

	}

	function releaseView( view ) {

		if ( view.matrix !== null ) attributes.remove( view.matrix );
		if ( view.color !== null ) attributes.remove( view.color );

		if ( view.geometry !== null ) {

			for ( const x of view.extras ) attributes.remove( x.dst );
			bindingStates.releaseStatesOfGeometry( view.geometry );

		}

		view.matrix = null;
		view.color = null;
		view.geometry = null;
		view.extras = [];
		view.written = false;

	}

	function release( state ) {

		for ( const view of state.views ) releaseView( view );
		state.views.length = 0;

	}

	function onDispose( event ) {

		const object = event.target;
		object.removeEventListener( 'dispose', onDispose );

		const state = states.get( object );

		if ( state !== undefined ) {

			release( state );
			states.delete( object );

		}

	}

	function createState( object ) {

		const state = {
			matAttr: null, cap: 0, n: - 1,
			matVer: - 1, colAttr: null, colVer: - 1, extras: [], extraVer: - 1,
			geometry: null, bs: new Float64Array( 4 ), world: new Float64Array( 16 ), pad: new Float64Array( 3 ),
			spheres: new Float32Array( 0 ), stamp: 0, views: []
		};

		object.addEventListener( 'dispose', onDispose );
		states.set( object, state );

		return state;

	}

	// Follows the source mesh; returns false when it cannot be handled this draw.
	function sync( object, geometry, state, options ) {

		const im = object.instanceMatrix;
		const n = Math.min( object.count, im.count );

		if ( state.matAttr !== im || state.colAttr !== object.instanceColor || state.cap !== im.count ) {

			release( state );
			state.matAttr = im;
			state.colAttr = object.instanceColor;
			state.cap = im.count;
			state.spheres = new Float32Array( im.count * 4 );
			state.n = - 1;
			// per-instance geometry attributes are checked against the new capacity
			state.geometry = null;

		}

		if ( state.geometry !== geometry ) {

			const extras = extrasOf( geometry, state.cap );
			if ( extras === null ) return false;

			release( state );
			state.geometry = geometry;
			state.extras = extras;
			state.n = - 1;

		}

		if ( geometry.boundingSphere === null ) geometry.computeBoundingSphere();

		const bs = geometry.boundingSphere;
		const w = object.matrixWorld.elements;
		const colVer = object.instanceColor !== null ? object.instanceColor.version : - 1;
		let extraVer = 0;
		for ( const x of state.extras ) extraVer += x.src.version;

		const margin = options.instanceCullMargin;
		const padding = options.instanceCullPadding;
		const pad = object.instanceCullPad || 0;

		let changed = state.n !== n || state.matVer !== im.version || state.colVer !== colVer || state.extraVer !== extraVer ||
			state.bs[ 0 ] !== bs.radius || state.bs[ 1 ] !== bs.center.x || state.bs[ 2 ] !== bs.center.y || state.bs[ 3 ] !== bs.center.z ||
			state.pad[ 0 ] !== margin || state.pad[ 1 ] !== padding || state.pad[ 2 ] !== pad;

		if ( changed === false ) {

			for ( let i = 0; i < 16; i ++ ) {

				if ( w[ i ] !== state.world[ i ] ) {

					changed = true;
					break;

				}

			}

		}

		if ( changed === false ) return true;

		state.n = n;
		state.matVer = im.version;
		state.colVer = colVer;
		state.extraVer = extraVer;
		state.bs[ 0 ] = bs.radius;
		state.bs[ 1 ] = bs.center.x;
		state.bs[ 2 ] = bs.center.y;
		state.bs[ 3 ] = bs.center.z;
		state.pad[ 0 ] = margin;
		state.pad[ 1 ] = padding;
		state.pad[ 2 ] = pad;
		for ( let i = 0; i < 16; i ++ ) state.world[ i ] = w[ i ];

		const mats = im.array;
		const sp = state.spheres;
		const cx = bs.center.x, cy = bs.center.y, cz = bs.center.z;
		const k = 1 + margin;
		const add = padding + pad;

		for ( let i = 0; i < n; i ++ ) {

			_m.fromArray( mats, i * 16 ).premultiply( object.matrixWorld );
			const e = _m.elements;
			const o = i * 4;
			sp[ o ] = e[ 0 ] * cx + e[ 4 ] * cy + e[ 8 ] * cz + e[ 12 ];
			sp[ o + 1 ] = e[ 1 ] * cx + e[ 5 ] * cy + e[ 9 ] * cz + e[ 13 ];
			sp[ o + 2 ] = e[ 2 ] * cx + e[ 6 ] * cy + e[ 10 ] * cz + e[ 14 ];
			sp[ o + 3 ] = bs.radius * _m.getMaxScaleOnAxis() * k + add;

		}

		state.stamp ++;

		return true;

	}

	function viewFor( state, camera ) {

		const views = state.views;

		for ( let i = 0; i < views.length; i ++ ) {

			if ( views[ i ].camera === camera ) return views[ i ];

		}

		let view;

		if ( views.length < MAX_VIEWS ) {

			view = {
				camera: null, world: new Float64Array( 16 ), proj: new Float64Array( 16 ), stamp: - 1,
				nVis: 0, order: new Uint32Array( state.cap ), written: false, writtenStamp: - 1, writtenN: - 1,
				matrix: null, color: null, geometry: null, extras: [], result: { count: 0, matrix: null, color: null, geometry: null }
			};
			views.push( view );

		} else {

			// least recently pushed camera gives its slot (and buffers) to this one
			view = views.shift();
			views.push( view );
			view.written = false;

		}

		view.camera = camera;
		view.stamp = - 1;

		return view;

	}

	function ensureBuffers( state, view, object ) {

		const cap = state.cap;

		if ( view.matrix === null ) {

			view.matrix = new InstancedBufferAttribute( new Float32Array( cap * 16 ), 16 );
			view.matrix.setUsage( DynamicDrawUsage );

		}

		if ( object.instanceColor !== null && view.color === null ) {

			const c = object.instanceColor;
			view.color = new InstancedBufferAttribute( new c.array.constructor( cap * c.itemSize ), c.itemSize, c.normalized );
			view.color.setUsage( DynamicDrawUsage );

		}

		if ( state.extras.length > 0 && view.geometry === null ) {

			const src = state.geometry;
			const geo = new BufferGeometry();
			geo.index = src.index;
			view.extras = [];

			for ( const name in src.attributes ) {

				const a = src.attributes[ name ];
				const x = state.extras.find( ( e ) => e.src === a );

				if ( x === undefined ) {

					geo.setAttribute( name, a );
					continue;

				}

				const d = new InstancedBufferAttribute( new a.array.constructor( cap * a.itemSize ), a.itemSize, a.normalized, 1 );
				d.setUsage( DynamicDrawUsage );
				geo.setAttribute( name, d );
				view.extras.push( { src: a, dst: d } );

			}

			for ( const g of src.groups ) geo.addGroup( g.start, g.count, g.materialIndex );
			geo.setDrawRange( src.drawRange.start, src.drawRange.count );
			geo.boundingSphere = src.boundingSphere;
			geo.boundingBox = src.boundingBox;
			view.geometry = geo;

		}

	}

	function upload( attribute, count ) {

		attribute.clearUpdateRanges();
		attribute.addUpdateRange( 0, count * attribute.itemSize );
		attribute.needsUpdate = true;
		attributes.update( attribute, gl.ARRAY_BUFFER );

	}

	function write( state, view, object ) {

		ensureBuffers( state, view, object );

		const nVis = view.nVis;
		const order = view.order;
		const src = object.instanceMatrix.array;
		const dst = view.matrix.array;

		for ( let k = 0; k < nVis; k ++ ) {

			const a = order[ k ] * 16;
			const b = k * 16;
			for ( let j = 0; j < 16; j ++ ) dst[ b + j ] = src[ a + j ];

		}

		upload( view.matrix, nVis );

		if ( view.color !== null && object.instanceColor !== null ) {

			const cs = object.instanceColor.itemSize;
			const ca = object.instanceColor.array;
			const cb = view.color.array;

			for ( let k = 0; k < nVis; k ++ ) {

				const a = order[ k ] * cs;
				const b = k * cs;
				for ( let j = 0; j < cs; j ++ ) cb[ b + j ] = ca[ a + j ];

			}

			upload( view.color, nVis );

		}

		for ( const x of view.extras ) {

			const s = x.src.itemSize;
			const xa = x.src.array;
			const xb = x.dst.array;

			for ( let k = 0; k < nVis; k ++ ) {

				const a = order[ k ] * s;
				const b = k * s;
				for ( let j = 0; j < s; j ++ ) xb[ b + j ] = xa[ a + j ];

			}

			upload( x.dst, nVis );

		}

		view.written = true;
		view.writtenStamp = state.stamp;
		view.writtenN = nVis;
		stats.writes ++;

	}

	/**
	 * Visible instances of an InstancedMesh for one camera draw.
	 * Returns null to draw the mesh as upstream (not handled, or every instance is in view), otherwise
	 * { count, matrix, color, geometry }: draw count instances with matrix (and color) bound in place of the mesh's own
	 * attributes and, when geometry is not null, with that geometry (it carries the compacted per-instance attributes).
	 */
	function view( object, geometry, material, camera, options ) {

		if ( eligible( object, geometry, options ) === false ) return null;

		const mp = properties.get( material );
		if ( mp.currentProgram === undefined || usesInstanceID( mp.currentProgram ) ) return null;

		let state = states.get( object );
		if ( state === undefined ) state = createState( object );

		if ( sync( object, geometry, state, options ) === false ) return null;

		const v = viewFor( state, camera );

		if ( v.stamp !== state.stamp || samePose( camera, v ) === false ) {

			_projScreen.multiplyMatrices( camera.projectionMatrix, camera.matrixWorldInverse );
			_frustum.setFromProjectionMatrix( _projScreen, camera.coordinateSystem !== undefined ? camera.coordinateSystem : WebGLCoordinateSystem );

			for ( let i = 0; i < 6; i ++ ) {

				const p = _frustum.planes[ i ];
				planes[ i * 4 ] = p.normal.x;
				planes[ i * 4 + 1 ] = p.normal.y;
				planes[ i * 4 + 2 ] = p.normal.z;
				planes[ i * 4 + 3 ] = p.constant;

			}

			const n = state.n;
			const sp = state.spheres;
			const order = v.order;
			let same = v.written && v.writtenStamp === state.stamp;
			let w = 0;

			for ( let i = 0; i < n; i ++ ) {

				const o = i * 4;
				const x = sp[ o ], y = sp[ o + 1 ], z = sp[ o + 2 ], r = sp[ o + 3 ];
				let inside = true;

				for ( let p = 0; p < 24; p += 4 ) {

					if ( planes[ p ] * x + planes[ p + 1 ] * y + planes[ p + 2 ] * z + planes[ p + 3 ] < - r ) {

						inside = false;
						break;

					}

				}

				if ( inside ) {

					if ( same && ( w >= v.writtenN || order[ w ] !== i ) ) same = false;
					order[ w ++ ] = i;

				}

			}

			stats.tests += n;

			if ( w !== v.writtenN ) same = false;

			v.nVis = w;
			v.stamp = state.stamp;
			for ( let i = 0; i < 16; i ++ ) {

				v.world[ i ] = camera.matrixWorld.elements[ i ];
				v.proj[ i ] = camera.projectionMatrix.elements[ i ];

			}

			if ( w > 0 && w < n ) {

				if ( same === false ) write( state, v, object );

			} else {

				// order was overwritten without a write, so it no longer describes the GPU copy
				v.written = false;

			}

		}

		if ( v.nVis === state.n ) return null;

		const res = v.result;
		res.count = v.nVis;
		res.matrix = v.matrix;
		res.color = object.instanceColor !== null ? v.color : null;
		res.geometry = v.geometry;

		return res;

	}

	return {
		view: view,
		usesInstanceID: usesInstanceID,
		stats: stats
	};

}

export { WebGLInstanceCull };
