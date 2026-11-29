/* global QUnit */

// YEOU: per-instance frustum culling of InstancedMesh camera draws (WebGLInstanceCull).

import { WebGLInstanceCull } from '../../../../../src/renderers/webgl/WebGLInstanceCull.js';
import { InstancedMesh } from '../../../../../src/objects/InstancedMesh.js';
import { BoxGeometry } from '../../../../../src/geometries/BoxGeometry.js';
import { InstancedBufferGeometry } from '../../../../../src/core/InstancedBufferGeometry.js';
import { InstancedBufferAttribute } from '../../../../../src/core/InstancedBufferAttribute.js';
import { MeshBasicMaterial } from '../../../../../src/materials/MeshBasicMaterial.js';
import { PerspectiveCamera } from '../../../../../src/cameras/PerspectiveCamera.js';
import { Matrix4 } from '../../../../../src/math/Matrix4.js';
import { Frustum } from '../../../../../src/math/Frustum.js';
import { Sphere } from '../../../../../src/math/Sphere.js';
import { Color } from '../../../../../src/math/Color.js';
import { DataTexture } from '../../../../../src/textures/DataTexture.js';
import { ShaderChunk } from '../../../../../src/renderers/shaders/ShaderChunk.js';

const OPTIONS = { instanceCullMin: 4, instanceCullMargin: 0.1, instanceCullPadding: 0.3 };

// Fake GL pieces: the module only needs shader sources, buffer uploads and VAO release.
function harness( vertexSource = 'void main() {}' ) {

	const log = { updates: [], removed: [], released: [] };
	const gl = { ARRAY_BUFFER: 34962, getShaderSource: ( s ) => s.source };
	const attributes = {
		update: ( a ) => {

			log.updates.push( { attribute: a, ranges: a.updateRanges.map( ( r ) => ( { start: r.start, count: r.count } ) ) } );
			a.clearUpdateRanges();

		},
		remove: ( a ) => log.removed.push( a )
	};
	const bindingStates = { releaseStatesOfGeometry: ( g ) => log.released.push( g ) };
	const program = { vertexShader: { source: vertexSource } };
	const properties = { get: () => ( { currentProgram: program } ) };

	return { cull: WebGLInstanceCull( gl, attributes, bindingStates, properties ), log, program };

}

// LCG so the scatter is the same every run.
function rng( seed ) {

	let s = seed >>> 0;
	return () => ( ( s = ( Math.imul( s, 1664525 ) + 1013904223 ) >>> 0 ) / 4294967296 );

}

function scatter( n, seed = 7, geometry = new BoxGeometry( 1, 2, 1 ) ) {

	const mesh = new InstancedMesh( geometry, new MeshBasicMaterial(), n );
	const r = rng( seed );
	const m = new Matrix4();

	for ( let i = 0; i < n; i ++ ) {

		m.makeRotationY( r() * 6.28 ).scale( { x: 0.5 + r(), y: 0.5 + r(), z: 0.5 + r() } ).setPosition( r() * 400 - 200, r() * 4, r() * 400 - 200 );
		mesh.setMatrixAt( i, m );

	}

	mesh.position.set( 3, 0, - 2 );
	mesh.updateMatrixWorld( true );

	return mesh;

}

function camera( x = 0, z = 0, yaw = 0 ) {

	const c = new PerspectiveCamera( 60, 16 / 9, 0.1, 1000 );
	c.position.set( x, 2, z );
	c.rotation.set( 0, yaw, 0 );
	c.updateMatrixWorld( true );

	return c;

}

// Reference answer: the same padded instance spheres tested with Frustum.intersectsSphere.
function expected( mesh, cam ) {

	const f = new Frustum().setFromProjectionMatrix( new Matrix4().multiplyMatrices( cam.projectionMatrix, cam.matrixWorldInverse ) );
	const g = mesh.geometry;
	g.computeBoundingSphere();
	const out = [];
	const m = new Matrix4();
	const s = new Sphere();

	for ( let i = 0; i < mesh.count; i ++ ) {

		mesh.getMatrixAt( i, m );
		m.premultiply( mesh.matrixWorld );
		s.copy( g.boundingSphere ).applyMatrix4( m );
		s.radius = g.boundingSphere.radius * m.getMaxScaleOnAxis() * ( 1 + OPTIONS.instanceCullMargin ) + OPTIONS.instanceCullPadding + mesh.instanceCullPad;
		if ( f.intersectsSphere( s ) ) out.push( i );

	}

	return out;

}

function rowsEqual( assert, res, mesh, order ) {

	let ok = true;

	for ( let k = 0; k < order.length && ok; k ++ ) {

		for ( let j = 0; j < 16; j ++ ) {

			if ( Math.fround( res.matrix.array[ k * 16 + j ] ) !== Math.fround( mesh.instanceMatrix.array[ order[ k ] * 16 + j ] ) ) ok = false;

		}

	}

	assert.ok( ok, 'compacted matrices are the visible instances in their original order' );

}

export default QUnit.module( 'Renderers', () => {

	QUnit.module( 'WebGL', () => {

		QUnit.module( 'WebGLInstanceCull', () => {

			QUnit.test( 'visible set equals a per-instance frustum test, in original order', ( assert ) => {

				const { cull } = harness();
				const mesh = scatter( 500 );
				const mat = mesh.material;

				for ( const [ x, z, yaw ] of [[ 0, 0, 0 ], [ 40, - 30, 1.2 ], [ - 120, 80, - 2.4 ], [ 0, 190, 0 ]] ) {

					const cam = camera( x, z, yaw );
					const want = expected( mesh, cam );
					const res = cull.view( mesh, mesh.geometry, mat, cam, OPTIONS );
					assert.ok( want.length > 0 && want.length < 500, `camera ${x},${z}: some but not all instances in view (${want.length})` );
					assert.ok( res !== null, 'a partial view returns compacted data' );
					assert.strictEqual( res.count, want.length, 'instance count matches the reference' );
					rowsEqual( assert, res, mesh, want );

				}

			} );

			QUnit.test( 'all in view draws as upstream, none in view draws nothing', ( assert ) => {

				const { cull } = harness();
				const mesh = scatter( 50 );
				const far = camera( 0, 0, 0 );
				far.position.set( 0, 3000, 0 );
				far.lookAt( 0, 0, 0 );
				far.far = 5000;
				far.updateProjectionMatrix();
				far.updateMatrixWorld( true );
				assert.strictEqual( cull.view( mesh, mesh.geometry, mesh.material, far, OPTIONS ), null, 'every instance visible: null (draw the mesh itself)' );

				const away = camera( 0, - 400, 0 ); // looks further down - z, away from the scatter
				const res = cull.view( mesh, mesh.geometry, mesh.material, away, OPTIONS );
				assert.strictEqual( expected( mesh, away ).length, 0, 'reference: nothing in view' );
				assert.ok( res !== null && res.count === 0, 'nothing visible: count 0' );

			} );

			QUnit.test( 'same pose and source reuse the view; TAA jitter counts as the same pose', ( assert ) => {

				const { cull, log } = harness();
				const mesh = scatter( 300 );
				const cam = camera( 10, 10, 0.7 );
				cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS );
				const tests = cull.stats.tests;
				const writes = cull.stats.writes;
				const ups = log.updates.length;

				cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS );
				cam.projectionMatrix.elements[ 8 ] += 0.002;
				cam.projectionMatrix.elements[ 9 ] -= 0.003;
				cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS );
				assert.strictEqual( cull.stats.tests, tests, 'no instance tests while the pose is unchanged' );
				assert.strictEqual( cull.stats.writes, writes, 'no rewrite' );
				assert.strictEqual( log.updates.length, ups, 'no upload' );

				cam.updateProjectionMatrix();
				cam.position.x += 1e-3;
				cam.updateMatrixWorld( true );
				const res = cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS );
				assert.ok( cull.stats.tests > tests, 'a real move re-tests' );
				assert.strictEqual( res.count, expected( mesh, cam ).length, 'and the result follows the new pose' );

			} );

			QUnit.test( 'unchanged visible set is not rewritten; uploads cover only the visible part', ( assert ) => {

				const { cull, log } = harness();
				const mesh = scatter( 300 );
				const cam = camera( 0, 0, 0.3 );
				const a = cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS );
				const up = log.updates[ log.updates.length - 1 ];
				assert.deepEqual( up.ranges, [ { start: 0, count: a.count * 16 } ], 'matrix upload range is the visible rows' );

				const writes = cull.stats.writes;
				cam.position.y += 1e-4; // moves, but not enough to change which instances touch the frustum
				cam.updateMatrixWorld( true );
				const b = cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS );
				assert.strictEqual( b.count, a.count, 'same set' );
				assert.strictEqual( cull.stats.writes, writes, 'same set after a move: no rewrite' );

			} );

			QUnit.test( 'source edits are followed', ( assert ) => {

				const { cull } = harness();
				const mesh = scatter( 200 );
				const cam = camera( 0, 0, 0 );
				cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS );

				// move a hidden instance into view and a visible one out
				const want0 = expected( mesh, cam );
				const hidden = [ ...Array( 200 ).keys() ].find( ( i ) => ! want0.includes( i ) );
				const shown = want0[ 0 ];
				mesh.setMatrixAt( hidden, new Matrix4().makeTranslation( 0, 2, - 20 ) );
				mesh.setMatrixAt( shown, new Matrix4().makeTranslation( 0, 2, 500 ) );
				mesh.instanceMatrix.needsUpdate = true;
				let res = cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS );
				const want1 = expected( mesh, cam );
				assert.ok( want1.includes( hidden ) && ! want1.includes( shown ), 'reference sees the edit' );
				assert.strictEqual( res.count, want1.length, 'count follows instanceMatrix.version' );
				rowsEqual( assert, res, mesh, want1 );

				// object transform
				mesh.position.x += 30;
				mesh.updateMatrixWorld( true );
				res = cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS );
				assert.strictEqual( res.count, expected( mesh, cam ).length, 'follows the object world matrix' );

				// count
				mesh.count = 120;
				res = cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS );
				const want2 = expected( mesh, cam );
				assert.strictEqual( res === null ? 120 : res.count, want2.length, 'follows count' );

			} );

			QUnit.test( 'colors and per-instance geometry attributes move with the matrices', ( assert ) => {

				const { cull } = harness();
				const geometry = new BoxGeometry( 1, 1, 1 );
				const tint = new InstancedBufferAttribute( new Float32Array( 300 * 2 ), 2 );
				for ( let i = 0; i < 300; i ++ ) tint.setXY( i, i, - i );
				geometry.setAttribute( 'tint', tint );
				const mesh = scatter( 300, 11, geometry );
				for ( let i = 0; i < 300; i ++ ) mesh.setColorAt( i, new Color( i / 300, 0.5, 1 - i / 300 ) );

				const cam = camera( - 20, 30, 2.0 );
				const want = expected( mesh, cam );
				const res = cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS );
				assert.strictEqual( res.count, want.length, 'count' );
				assert.ok( res.color !== null && res.geometry !== null, 'compacted color and geometry' );

				let ok = true;
				const t = res.geometry.attributes.tint;
				for ( let k = 0; k < want.length; k ++ ) {

					const i = want[ k ];
					if ( t.getX( k ) !== i || t.getY( k ) !== - i ) ok = false;
					for ( let j = 0; j < 3; j ++ ) if ( res.color.array[ k * 3 + j ] !== mesh.instanceColor.array[ i * 3 + j ] ) ok = false;

				}

				assert.ok( ok, 'row k of every per-instance attribute is the k-th visible instance' );
				assert.strictEqual( res.geometry.attributes.position, geometry.attributes.position, 'vertex attributes are shared' );
				assert.strictEqual( res.geometry.index, geometry.index, 'index is shared' );

			} );

			QUnit.test( 'an all-visible pass in between does not leave a stale copy', ( assert ) => {

				const { cull } = harness();
				const mesh = scatter( 200, 3 );
				const near = camera( 0, 0, 0 );
				const a = cull.view( mesh, mesh.geometry, mesh.material, near, OPTIONS );
				assert.ok( a !== null && a.count > 0 );

				// the same camera object sees everything, then a different subset
				near.position.set( 0, 3000, 0 );
				near.lookAt( 0, 0, 0 );
				near.far = 5000;
				near.updateProjectionMatrix();
				near.updateMatrixWorld( true );
				assert.strictEqual( cull.view( mesh, mesh.geometry, mesh.material, near, OPTIONS ), null );

				near.position.set( 50, 2, 50 );
				near.rotation.set( 0, 0.9, 0 );
				near.far = 1000;
				near.updateProjectionMatrix();
				near.updateMatrixWorld( true );
				const want = expected( mesh, near );
				const c = cull.view( mesh, mesh.geometry, mesh.material, near, OPTIONS );
				assert.strictEqual( c.count, want.length );
				rowsEqual( assert, c, mesh, want );

			} );

			QUnit.test( 'two cameras keep separate copies', ( assert ) => {

				const { cull } = harness();
				const mesh = scatter( 300, 5 );
				const c1 = camera( 0, 0, 0 );
				const c2 = camera( 0, 0, Math.PI );
				const r1 = cull.view( mesh, mesh.geometry, mesh.material, c1, OPTIONS );
				const n1 = r1.count;
				const m1 = r1.matrix;
				const r2 = cull.view( mesh, mesh.geometry, mesh.material, c2, OPTIONS );
				assert.notStrictEqual( r2.matrix, m1, 'own buffer per camera' );
				const writes = cull.stats.writes;
				const r1b = cull.view( mesh, mesh.geometry, mesh.material, c1, OPTIONS );
				assert.strictEqual( r1b.count, n1, 'first camera unchanged' );
				assert.strictEqual( cull.stats.writes, writes, 'alternating cameras do not rewrite' );

			} );

			QUnit.test( 'meshes that must draw as upstream', ( assert ) => {

				const cam = camera( 0, 0, 0 );
				let h = harness();

				let mesh = scatter( 200 );
				mesh.instanceCull = false;
				assert.strictEqual( h.cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS ), null, 'instanceCull false' );

				mesh = scatter( 200 );
				mesh.frustumCulled = false;
				assert.strictEqual( h.cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS ), null, 'frustumCulled false' );
				mesh.instanceCull = true;
				assert.ok( h.cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS ) !== null, 'frustumCulled false with instanceCull true is culled' );

				mesh = scatter( 200 );
				mesh.morphTexture = new DataTexture( new Float32Array( 4 ), 1, 1 );
				assert.strictEqual( h.cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS ), null, 'morphTexture' );

				mesh = scatter( 3 );
				assert.strictEqual( h.cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS ), null, 'below instanceCullMin' );

				const ig = new InstancedBufferGeometry().copy( new BoxGeometry( 1, 1, 1 ) );
				mesh = scatter( 200, 7, ig );
				assert.strictEqual( h.cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS ), null, 'InstancedBufferGeometry' );

				const g2 = new BoxGeometry( 1, 1, 1 );
				g2.setAttribute( 'shared', new InstancedBufferAttribute( new Float32Array( 100 ), 1, false, 2 ) );
				mesh = scatter( 200, 7, g2 );
				assert.strictEqual( h.cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS ), null, 'meshPerAttribute != 1' );

				h = harness( 'void main() { float k = float( gl_InstanceID ); }' );
				mesh = scatter( 200 );
				assert.strictEqual( h.cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS ), null, 'program reads gl_InstanceID' );
				assert.ok( h.cull.usesInstanceID( h.program ), 'usesInstanceID' );

			} );

			QUnit.test( 'gl_InstanceID only counts in live code', ( assert ) => {

				const cam = camera( 0, 0, 0 );
				const live = ( src ) => harness( src ).cull.usesInstanceID( harness( src ).program );
				const chunk = 'void main() {\n' + ShaderChunk.morphinstance_vertex + '\n}';

				assert.notOk( live( chunk ), 'built-in morphinstance chunk without USE_INSTANCING_MORPH' );
				assert.ok( live( '#define USE_INSTANCING_MORPH\n' + chunk ), 'same chunk with the define' );
				assert.notOk( live( '// gl_InstanceID\n/* gl_InstanceID */\nvoid main() {}' ), 'comments' );
				assert.ok( live( '#define IID float( gl_InstanceID )\nvoid main() { float k = IID; }' ), 'macro body' );
				assert.ok( live( '#if NUM_X > 0\nfloat k = float( gl_InstanceID );\n#endif' ), 'unknown #if counts as live' );
				assert.ok( live( '#ifdef A\n#else\nfloat k = float( gl_InstanceID );\n#endif' ), '#else of an undefined #ifdef' );
				assert.notOk( live( '#define A\n#ifdef A\n#else\nfloat k = float( gl_InstanceID );\n#endif' ), '#else of a defined #ifdef' );
				assert.notOk( live( '#ifndef B\n#ifdef A\nfloat k = float( gl_InstanceID );\n#endif\n#endif' ), 'nested dead branch' );

				const h = harness( chunk );
				const mesh = scatter( 200 );
				assert.ok( h.cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS ) !== null, 'built-in material source is culled' );

			} );

			QUnit.test( 'instanceCullPad widens the spheres', ( assert ) => {

				const { cull } = harness();
				const mesh = scatter( 400, 13 );
				const cam = camera( 5, 5, 0.4 );
				const a = cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS ).count;
				mesh.instanceCullPad = 25;
				const b = cull.view( mesh, mesh.geometry, mesh.material, cam, OPTIONS ).count;
				assert.strictEqual( b, expected( mesh, cam ).length, 'padded reference' );
				assert.ok( b > a, `more instances kept (${a} -> ${b})` );

			} );

			QUnit.test( 'dispose releases the copies', ( assert ) => {

				const { cull, log } = harness();
				const geometry = new BoxGeometry( 1, 1, 1 );
				geometry.setAttribute( 'tint', new InstancedBufferAttribute( new Float32Array( 200 ), 1 ) );
				const mesh = scatter( 200, 9, geometry );
				mesh.setColorAt( 0, new Color( 1, 0, 0 ) );
				const res = cull.view( mesh, mesh.geometry, mesh.material, camera( 0, 0, 0 ), OPTIONS );
				const own = [ res.matrix, res.color, res.geometry.attributes.tint ];
				mesh.dispose();
				assert.ok( own.every( ( a ) => log.removed.includes( a ) ), 'matrix, color and attribute copies removed' );
				assert.ok( ! log.removed.includes( mesh.instanceMatrix ), 'the mesh\'s own attribute is left alone' );
				assert.deepEqual( log.released, [ res.geometry ], 'VAOs of the compacted geometry released' );

			} );

		} );

	} );

} );
