/* global QUnit */

// YEOU: helpers of the layered shadow cache (partial static redraws).

import { vpShift, shiftStrips, mergeRects, matrixChanged } from '../../../../../src/renderers/webgl/WebGLShadowCache.js';
import { Matrix4 } from '../../../../../src/math/Matrix4.js';
import { Vector3 } from '../../../../../src/math/Vector3.js';
import { Quaternion } from '../../../../../src/math/Quaternion.js';
import { MathUtils } from '../../../../../src/math/MathUtils.js';
import { OrthographicCamera } from '../../../../../src/cameras/OrthographicCamera.js';

// A typical world matrix: metric position with fractions, rotated about Y.
function world( x, y, z, deg ) {

	return new Matrix4().compose( new Vector3( x, y, z ), new Quaternion().setFromAxisAngle( new Vector3( 0, 1, 0 ), MathUtils.degToRad( deg ) ), new Vector3( 1, 1, 1 ) );

}

// Shadow camera set up like DirectionalLightShadow.updateMatrices (lookAt), centre snapped to the texel grid.
const MAP = 4096;
const S = 760;
const texel = ( 2 * S ) / MAP;
const dir = new Vector3( - 0.42, 0.78, 0.46 ).normalize();
const fwd = dir.clone().negate();
const right = new Vector3( 0, 1, 0 ).cross( fwd ).normalize();
const up = new Vector3().crossVectors( fwd, right );

function vpAt( ri, ui, dd, d = dir ) {

	const c = new Vector3().addScaledVector( right, ri * texel ).addScaledVector( up, ui * texel ).addScaledVector( fwd, dd );
	const cam = new OrthographicCamera( - S, S, S, - S, 10, 3400 );
	cam.position.copy( c ).addScaledVector( d, 1600 );
	cam.lookAt( c );
	cam.updateMatrixWorld();
	const m = new Matrix4().multiplyMatrices( cam.projectionMatrix, cam.matrixWorldInverse );
	return Float64Array.from( m.elements );

}

export default QUnit.module( 'Renderers', () => {

	QUnit.module( 'WebGL', () => {

		QUnit.module( 'WebGLShadowCache', () => {

			QUnit.test( 'matrixChanged: unchanged object against a double precision snapshot', ( assert ) => {

				const m = world( 0.1, 12.3, - 7.7, 31 );
				const kept = Float64Array.from( m.elements );
				for ( let i = 0; i < 5; i ++ ) assert.strictEqual( matrixChanged( m.elements, kept ), false );

			} );

			QUnit.test( 'matrixChanged: any move or turn counts', ( assert ) => {

				const kept = Float64Array.from( world( 0.1, 12.3, - 7.7, 31 ).elements );
				assert.strictEqual( matrixChanged( world( 0.1, 12.3, - 7.6999, 31 ).elements, kept ), true );
				assert.strictEqual( matrixChanged( world( 0.1, 12.3, - 7.7, 31.001 ).elements, kept ), true );

			} );

			QUnit.test( 'matrixChanged: a single precision snapshot would report a change (why snapshots are Float64)', ( assert ) => {

				const m = world( 0.1, 12.3, - 7.7, 31 );
				assert.strictEqual( matrixChanged( m.elements, Float32Array.from( m.elements ) ), true );
				const id = world( 0, 0, 0, 0 );
				assert.strictEqual( matrixChanged( id.elements, Float32Array.from( id.elements ) ), false );

			} );

			QUnit.test( 'vpShift: whole-texel pan at the same depth', ( assert ) => {

				const s = vpShift( vpAt( 1203, - 887, 41.7 ), vpAt( 1203 + 37, - 887 - 12, 41.7 ), MAP, MAP );
				assert.notStrictEqual( s, null );
				assert.strictEqual( Math.abs( s[ 0 ] ), 37 );
				assert.strictEqual( Math.abs( s[ 1 ] ), 12 );

			} );

			QUnit.test( 'vpShift: the shift maps old texels onto new ones', ( assert ) => {

				const a = vpAt( 500, 300, - 12 );
				const b = vpAt( 520, 291, - 12 );
				const s = vpShift( a, b, MAP, MAP );
				const p = new Vector3( 33.3, 4.1, - 71.9 );
				const pa = p.clone().applyMatrix4( new Matrix4().fromArray( a ) );
				const pb = p.clone().applyMatrix4( new Matrix4().fromArray( b ) );
				assert.ok( Math.abs( ( pb.x - pa.x ) * MAP / 2 - s[ 0 ] ) < 1e-3 );
				assert.ok( Math.abs( ( pb.y - pa.y ) * MAP / 2 - s[ 1 ] ) < 1e-3 );

			} );

			QUnit.test( 'vpShift: same camera is [0, 0]', ( assert ) => {

				const a = vpAt( 10, 20, 5 );
				assert.deepEqual( vpShift( a, Float64Array.from( a ), MAP, MAP ), [ 0, 0 ] );

			} );

			QUnit.test( 'vpShift: depth change, half texel or a turned sun give null', ( assert ) => {

				const a = vpAt( 1203, - 887, 41.7 );
				assert.strictEqual( vpShift( a, vpAt( 1210, - 887, 45 ), MAP, MAP ), null );
				assert.strictEqual( vpShift( a, vpAt( 1210.5, - 887, 41.7 ), MAP, MAP ), null );
				const d2 = dir.clone().applyAxisAngle( new Vector3( 0, 1, 0 ), 0.001 );
				assert.strictEqual( vpShift( a, vpAt( 1203, - 887, 41.7, d2 ), MAP, MAP ), null );

			} );

			QUnit.test( 'shiftStrips: the edge opposite the shift is exposed', ( assert ) => {

				assert.deepEqual( shiftStrips( 5, 0, 100, 80 ), [[ 0, 0, 5, 80 ]] );
				assert.deepEqual( shiftStrips( - 5, 0, 100, 80 ), [[ 95, 0, 100, 80 ]] );
				assert.deepEqual( shiftStrips( 0, 7, 100, 80 ), [[ 0, 0, 100, 7 ]] );
				assert.deepEqual( shiftStrips( 0, - 7, 100, 80 ), [[ 0, 73, 100, 80 ]] );
				assert.deepEqual( shiftStrips( 3, - 2, 100, 80 ), [[ 0, 0, 3, 80 ], [ 0, 78, 100, 80 ]] );
				assert.deepEqual( shiftStrips( 0, 0, 100, 80 ), [] );

			} );

			QUnit.test( 'shiftStrips: shifting past the map exposes all of it', ( assert ) => {

				assert.deepEqual( shiftStrips( 100, 0, 100, 80 ), [[ 0, 0, 100, 80 ]] );
				assert.deepEqual( shiftStrips( 0, - 80, 100, 80 ), [[ 0, 0, 100, 80 ]] );

			} );

			QUnit.test( 'mergeRects: clip to the map, drop empty, widen to whole texels', ( assert ) => {

				assert.deepEqual( mergeRects( [[ - 10, 5.5, 20.2, 30 ], [ 50, 50, 50, 60 ]], 100, 100, 6, 0.55 ), [[ 0, 5, 21, 30 ]] );

			} );

			QUnit.test( 'mergeRects: overlapping rects merge, others stay', ( assert ) => {

				const out = mergeRects( [[ 0, 0, 10, 10 ], [ 5, 5, 15, 15 ], [ 40, 40, 45, 45 ]], 100, 100, 6, 0.55 );
				assert.strictEqual( out.length, 2 );
				assert.ok( out.some( ( r ) => r.join() === '0,0,15,15' ) );
				assert.ok( out.some( ( r ) => r.join() === '40,40,45,45' ) );

			} );

			QUnit.test( 'mergeRects: merging repeats until stable', ( assert ) => {

				assert.deepEqual( mergeRects( [[ 0, 0, 10, 10 ], [ 20, 0, 30, 10 ], [ 8, 2, 22, 4 ]], 100, 100, 6, 0.55 ), [[ 0, 0, 30, 10 ]] );

			} );

			QUnit.test( 'mergeRects: more than maxRects collapse into one bound', ( assert ) => {

				const rects = [ 0, 1, 2 ].map( ( i ) => [ i * 10, 0, i * 10 + 2, 2 ] );
				assert.deepEqual( mergeRects( rects, 100, 100, 2, 0.55 ), [[ 0, 0, 22, 2 ]] );

			} );

			QUnit.test( 'mergeRects: area above fullK of the map gives null', ( assert ) => {

				assert.strictEqual( mergeRects( [[ 0, 0, 100, 60 ]], 100, 100, 6, 0.55 ), null );
				assert.deepEqual( mergeRects( [[ 0, 0, 100, 50 ]], 100, 100, 6, 0.55 ), [[ 0, 0, 100, 50 ]] );

			} );

		} );

	} );

} );
