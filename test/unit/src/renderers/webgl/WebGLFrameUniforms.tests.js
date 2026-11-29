/* global QUnit */

// YEOU: shared frame uniform blocks (WebGLRenderer.yeou.sharedFrameUBO). The GL side (binding, offsets reported by
// the driver, pixels with the switch on and off) needs a browser; these tests cover layout, source rewriting and the
// values written into the buffers.

import {
	frameBlocks,
	stripShared,
	cameraLayout,
	lightsLayout,
	structLayout,
	cameraMembers,
	lightsMembers,
	writeCamera,
	writeLights,
	hasOwnCameraUniform
} from '../../../../../src/renderers/webgl/WebGLFrameUniforms.js';
import { ShaderLib } from '../../../../../src/renderers/shaders/ShaderLib.js';
import { ShaderChunk } from '../../../../../src/renderers/shaders/ShaderChunk.js';
import { WebGLLights } from '../../../../../src/renderers/webgl/WebGLLights.js';
import { DirectionalLight } from '../../../../../src/lights/DirectionalLight.js';
import { PointLight } from '../../../../../src/lights/PointLight.js';
import { SpotLight } from '../../../../../src/lights/SpotLight.js';
import { HemisphereLight } from '../../../../../src/lights/HemisphereLight.js';
import { AmbientLight } from '../../../../../src/lights/AmbientLight.js';
import { PerspectiveCamera } from '../../../../../src/cameras/PerspectiveCamera.js';
import { Vector3 } from '../../../../../src/math/Vector3.js';

// Same as WebGLProgram's include resolution and light count replacement.
function resolve( source ) {

	return source.replace( /^[ \t]*#include +<([\w\d./]+)>/gm, ( m, name ) => resolve( ShaderChunk[ name ] ) );

}

function withCounts( source, p ) {

	const coords = p.numSpotLightShadows + p.numSpotLightMaps - p.numSpotLightShadowsWithMaps;

	return source
		.replace( /NUM_DIR_LIGHTS/g, p.numDirLights )
		.replace( /NUM_SPOT_LIGHTS/g, p.numSpotLights )
		.replace( /NUM_SPOT_LIGHT_MAPS/g, p.numSpotLightMaps )
		.replace( /NUM_SPOT_LIGHT_COORDS/g, coords )
		.replace( /NUM_RECT_AREA_LIGHTS/g, p.numRectAreaLights )
		.replace( /NUM_POINT_LIGHTS/g, p.numPointLights )
		.replace( /NUM_HEMI_LIGHTS/g, p.numHemiLights )
		.replace( /NUM_DIR_LIGHT_SHADOWS/g, p.numDirLightShadows )
		.replace( /NUM_SPOT_LIGHT_SHADOWS_WITH_MAPS/g, p.numSpotLightShadowsWithMaps )
		.replace( /NUM_SPOT_LIGHT_SHADOWS/g, p.numSpotLightShadows )
		.replace( /NUM_POINT_LIGHT_SHADOWS/g, p.numPointLightShadows );

}

function params( extra = {} ) {

	return Object.assign( {
		isRawShaderMaterial: false,
		yeouCameraUBO: true,
		yeouLightsUBO: true,
		logarithmicDepthBuffer: false,
		uniforms: {},
		numDirLights: 2,
		numDirLightShadows: 1,
		numSpotLights: 2,
		numSpotLightShadows: 1,
		numSpotLightMaps: 1,
		numSpotLightShadowsWithMaps: 0,
		numPointLights: 2,
		numPointLightShadows: 1,
		numHemiLights: 1,
		numRectAreaLights: 1
	}, extra );

}

const SHARED = /\buniform\b[^;]*\b(projectionMatrix|viewMatrix|cameraPosition|isOrthographic|ambientLightColor|lightProbe|directionalLights|directionalLightShadows|directionalShadowMatrix|spotLights|spotLightShadows|spotLightMatrix|pointLights|pointLightShadows|pointShadowMatrix|hemisphereLights|rectAreaLights)\b/;

const LIT = [ 'lambert', 'phong', 'standard', 'physical', 'toon', 'shadow' ];

export default QUnit.module( 'Renderers', () => {

	QUnit.module( 'WebGL', () => {

		QUnit.module( 'WebGLFrameUniforms', () => {

			QUnit.test( 'std140 layout of the camera block', ( assert ) => {

				const c = cameraLayout( false ).byName;
				assert.deepEqual( [ c.projectionMatrix.offset, c.viewMatrix.offset, c.cameraPosition.offset, c.isOrthographic.offset ], [ 0, 64, 128, 140 ] );
				assert.strictEqual( cameraLayout( false ).size, 144 );

				const l = cameraLayout( true );
				assert.strictEqual( l.byName.logDepthBufFC.offset, 144 );
				assert.strictEqual( l.size, 160 );

			} );

			QUnit.test( 'std140 layout of the light structs', ( assert ) => {

				assert.deepEqual( structLayout( 'DirectionalLight' ), { align: 16, size: 32, offsets: { direction: 0, color: 16 } } );
				assert.deepEqual( structLayout( 'PointLight' ).offsets, { position: 0, color: 16, distance: 28, decay: 32 } );
				assert.strictEqual( structLayout( 'PointLight' ).size, 48 );
				assert.deepEqual( structLayout( 'SpotLight' ).offsets, { position: 0, direction: 16, color: 32, distance: 44, decay: 48, coneCos: 52, penumbraCos: 56 } );
				assert.strictEqual( structLayout( 'SpotLight' ).size, 64 );
				assert.deepEqual( structLayout( 'DirectionalLightShadow' ).offsets, { shadowIntensity: 0, shadowBias: 4, shadowNormalBias: 8, shadowRadius: 12, shadowMapSize: 16 } );
				assert.strictEqual( structLayout( 'DirectionalLightShadow' ).size, 32 );
				assert.deepEqual( structLayout( 'PointLightShadow' ).offsets, { shadowIntensity: 0, shadowBias: 4, shadowNormalBias: 8, shadowRadius: 12, shadowMapSize: 16, shadowCameraNear: 24, shadowCameraFar: 28 } );
				assert.strictEqual( structLayout( 'PointLightShadow' ).size, 32 );
				assert.strictEqual( structLayout( 'HemisphereLight' ).size, 48 );
				assert.strictEqual( structLayout( 'RectAreaLight' ).size, 64 );

			} );

			QUnit.test( 'std140 layout of the lights block follows the counts', ( assert ) => {

				// dir 2, dir shadows 1, spot 2, spot shadows 1, spot coords 2, point 2, point shadows 1, hemi 1, rect 1
				const l = lightsLayout( [ 2, 1, 2, 1, 2, 2, 1, 1, 1 ] );
				const o = {};
				for ( const m of l.members ) o[ m.name ] = [ m.offset, m.stride ];

				assert.deepEqual( o, {
					ambientLightColor: [ 0, 0 ],
					lightProbe: [ 16, 16 ],
					directionalLights: [ 160, 32 ],
					directionalLightShadows: [ 224, 32 ],
					directionalShadowMatrix: [ 256, 64 ],
					spotLights: [ 320, 64 ],
					spotLightShadows: [ 448, 32 ],
					spotLightMatrix: [ 480, 64 ],
					pointLights: [ 608, 48 ],
					pointLightShadows: [ 704, 32 ],
					pointShadowMatrix: [ 736, 64 ],
					hemisphereLights: [ 800, 48 ],
					rectAreaLights: [ 848, 64 ]
				} );
				assert.strictEqual( l.size, 912 );

				const none = lightsLayout( [ 0, 0, 0, 0, 0, 0, 0, 0, 0 ] );
				assert.deepEqual( none.members.map( ( m ) => m.name ), [ 'ambientLightColor', 'lightProbe' ] );
				assert.strictEqual( none.size, 160 );

			} );

			QUnit.test( 'every built-in shader takes the blocks and keeps no shared declaration', ( assert ) => {

				for ( const id of Object.keys( ShaderLib ) ) {

					for ( const logDepth of [ false, true ] ) {

						const p = params( { yeouLightsUBO: LIT.includes( id ), logarithmicDepthBuffer: logDepth, uniforms: ShaderLib[ id ].uniforms } );
						const vs = withCounts( resolve( ShaderLib[ id ].vertexShader ), p );
						const fs = withCounts( resolve( ShaderLib[ id ].fragmentShader ), p );
						const r = frameBlocks( p, vs, fs );

						assert.strictEqual( r.camera, true, id + ' camera block' );
						assert.strictEqual( r.lights, LIT.includes( id ), id + ' lights block' );

						if ( r.lights ) {

							assert.notOk( SHARED.test( r.vertexShader ), id + ' vertex keeps no shared uniform' );
							assert.notOk( SHARED.test( r.fragmentShader ), id + ' fragment keeps no shared uniform' );
							assert.notOk( /\bstruct\s+(DirectionalLight|PointLight|SpotLight|DirectionalLightShadow)\b/.test( r.fragmentShader ), id + ' light structs moved to the prefix' );

						}

						if ( logDepth ) assert.notOk( /\buniform\s+float\s+logDepthBufFC\b/.test( r.fragmentShader ), id + ' logDepthBufFC in the block' );
						assert.ok( r.prefix.includes( 'uniform yeouCamera' ), id + ' prefix has the camera block' );

					}

				}

			} );

			QUnit.test( 'same-name redeclarations of patched shaders are absorbed', ( assert ) => {

				const p = params( { yeouLightsUBO: true } );
				const fs = withCounts( resolve( ShaderLib.standard.fragmentShader ), p )
					.replace( 'void main() {', 'uniform mat4 projectionMatrix;\n#if defined(USE_SHADOWMAP) && 1 > 0\nuniform mat4 directionalShadowMatrix[ 1 ];\n#endif\nvoid main() {' );
				const vs = withCounts( resolve( ShaderLib.standard.vertexShader ), p );
				const r = frameBlocks( p, vs, fs );

				assert.strictEqual( r.camera, true );
				assert.strictEqual( r.lights, true );
				assert.notOk( /uniform\s+mat4\s+(projectionMatrix|directionalShadowMatrix)\b/.test( r.fragmentShader ) );

				// two declarations on one line (as in WebGL post shaders)
				const one = stripShared( 'uniform mat4 modelViewMatrix; uniform mat4 projectionMatrix;\nvoid main(){}', cameraMembers( false ), false );
				assert.strictEqual( one, 'uniform mat4 modelViewMatrix; \nvoid main(){}' );

			} );

			QUnit.test( 'a declaration that does not match turns only that block off', ( assert ) => {

				const p = params();
				const vs = withCounts( resolve( ShaderLib.standard.vertexShader ), p );
				const fs = withCounts( resolve( ShaderLib.standard.fragmentShader ), p );

				const wrongSize = frameBlocks( p, vs, fs.replace( 'void main() {', 'uniform mat4 directionalShadowMatrix[ 3 ];\nvoid main() {' ) );
				assert.strictEqual( wrongSize.camera, true );
				assert.strictEqual( wrongSize.lights, false );
				assert.ok( /uniform DirectionalLight directionalLights\[ 2 \]/.test( wrongSize.fragmentShader ), 'light uniforms kept as they were' );

				const wrongType = frameBlocks( p, vs, fs.replace( 'void main() {', 'uniform vec4 cameraPosition;\nvoid main() {' ) );
				assert.strictEqual( wrongType.camera, false );
				assert.strictEqual( wrongType.lights, true );

				const list = frameBlocks( p, vs, fs.replace( 'void main() {', 'uniform vec3 a, cameraPosition;\nvoid main() {' ) );
				assert.strictEqual( list.camera, false, 'declaration lists are not rewritten' );

				const struct = frameBlocks( p, vs, fs.replace( 'struct PointLight {', 'struct PointLight {\n\t\tfloat extra;' ) );
				assert.strictEqual( struct.lights, false, 'a different light struct keeps the old uniforms' );

				const unknownSize = stripShared( 'uniform mat4 directionalShadowMatrix[ N ];', lightsMembers( [ 2, 1, 0, 0, 0, 0, 0, 0, 0 ] ), true );
				assert.strictEqual( unknownSize, null );

			} );

			QUnit.test( 'material switches', ( assert ) => {

				const vs = 'void main(){ gl_Position = projectionMatrix * viewMatrix * vec4( cameraPosition, 1.0 ); }';
				const fs = 'void main(){ gl_FragColor = vec4( 1.0 ); }';

				const raw = frameBlocks( params( { isRawShaderMaterial: true } ), vs, fs );
				assert.deepEqual( [ raw.camera, raw.lights, raw.prefix ], [ false, false, '' ] );

				const override = frameBlocks( params( { yeouLightsUBO: false, uniforms: { cameraPosition: { value: null } } } ), vs, fs );
				assert.strictEqual( override.camera, false, 'own camera uniform keeps the old path' );

				const off = frameBlocks( params( { yeouCameraUBO: false, yeouLightsUBO: false } ), vs, fs );
				assert.deepEqual( [ off.camera, off.lights, off.prefix, off.vertexShader ], [ false, false, '', vs ] );

				assert.strictEqual( hasOwnCameraUniform( { viewMatrix: {} } ), true );
				assert.strictEqual( hasOwnCameraUniform( Object.create( { viewMatrix: {} } ) ), false );
				assert.strictEqual( hasOwnCameraUniform( { uColor: {} } ), false );

			} );

			QUnit.test( 'isOrthographic stays false for materials upstream does not upload it for', ( assert ) => {

				const vs = 'void main(){ gl_Position = isOrthographic ? vec4( cameraPosition, 1.0 ) : vec4( 0.0 ); }';
				const fs = 'void main(){ gl_FragColor = vec4( 1.0 ); }';
				const define = '#define isOrthographic false';

				const listed = frameBlocks( params( { yeouLightsUBO: false, yeouOrthoUniform: true } ), vs, fs );
				assert.strictEqual( listed.camera, true );
				assert.notOk( listed.prefix.includes( define ), 'listed materials read the block' );

				const depth = frameBlocks( params( { yeouLightsUBO: false, yeouOrthoUniform: false } ), vs, fs );
				assert.strictEqual( depth.camera, true );
				assert.ok( depth.prefix.indexOf( define ) > depth.prefix.indexOf( 'uniform yeouCamera' ), 'the constant comes after the block member' );
				assert.ok( /\tbool isOrthographic;/.test( depth.prefix ), 'the block layout keeps the member' );

				const off = frameBlocks( params( { yeouCameraUBO: false, yeouLightsUBO: false, yeouOrthoUniform: false } ), vs, fs );
				assert.notOk( off.prefix.includes( define ), 'no constant without the camera block' );

			} );

			QUnit.test( 'writeCamera fills the std140 slots', ( assert ) => {

				const camera = new PerspectiveCamera( 50, 1.5, 0.1, 100 );
				camera.position.set( 1, 2, 3 );
				camera.lookAt( 0, 0, 0 );
				camera.updateMatrixWorld();

				const layout = cameraLayout( true );
				const buffer = new ArrayBuffer( layout.size );
				const f = new Float32Array( buffer ), u = new Uint32Array( buffer );
				writeCamera( f, u, layout, camera.projectionMatrix, camera.matrixWorldInverse, new Vector3().setFromMatrixPosition( camera.matrixWorld ), false, 0.25 );

				assert.deepEqual( Array.from( f.subarray( 0, 16 ) ), Array.from( Float32Array.from( camera.projectionMatrix.elements ) ) );
				assert.deepEqual( Array.from( f.subarray( 16, 32 ) ), Array.from( Float32Array.from( camera.matrixWorldInverse.elements ) ) );
				assert.deepEqual( Array.from( f.subarray( 32, 35 ) ), [ 1, 2, 3 ] );
				assert.strictEqual( u[ 35 ], 0 );
				assert.strictEqual( f[ 36 ], 0.25 );

			} );

			QUnit.test( 'writeLights copies WebGLLights.state into the program layout', ( assert ) => {

				const lights = new WebGLLights( { has: () => true } );
				const dir = new DirectionalLight( 0xff8000, 2 );
				dir.position.set( 0, 10, 0 );
				dir.castShadow = true;
				dir.shadow.bias = - 0.001;
				dir.shadow.normalBias = 0.02;
				dir.shadow.mapSize.set( 1024, 512 );
				dir.shadow.matrix.makeTranslation( 7, 8, 9 );
				const point = new PointLight( 0x00ff00, 3, 12, 2 );
				point.position.set( 1, 2, 3 );
				const spot = new SpotLight( 0x0000ff, 4, 20, 0.5, 0.25, 1 );
				const hemi = new HemisphereLight( 0xffffff, 0x000000, 0.5 );
				const ambient = new AmbientLight( 0x204060, 1 );
				const all = [ dir, point, spot, hemi, ambient ];
				for ( const l of all ) l.updateMatrixWorld();
				dir.target.updateMatrixWorld();
				spot.target.updateMatrixWorld();

				const camera = new PerspectiveCamera();
				camera.position.set( 0, 0, 5 );
				camera.updateMatrixWorld();

				lights.setup( all );
				lights.setupView( all, camera );

				const counts = [ 1, 1, 1, 0, 0, 1, 0, 1, 0 ];
				const layout = lightsLayout( counts );
				const f = new Float32Array( layout.size / 4 );
				writeLights( f, layout, lights.state );

				const by = layout.byName;
				const at = ( m, i, member ) => ( by[ m ].offset + i * by[ m ].stride + ( member === null ? 0 : structLayout( by[ m ].type ).offsets[ member ] ) ) >> 2;
				const near = ( a, b ) => Math.abs( a - b ) < 1e-6;

				assert.ok( near( f[ 0 ], lights.state.ambient[ 0 ] ) && near( f[ 2 ], lights.state.ambient[ 2 ] ), 'ambient' );

				const d = lights.state.directional[ 0 ];
				assert.ok( near( f[ at( 'directionalLights', 0, 'direction' ) + 1 ], d.direction.y ), 'directional direction (view space)' );
				assert.ok( near( f[ at( 'directionalLights', 0, 'color' ) ], 2 ), 'directional color x intensity' );

				assert.ok( near( f[ at( 'directionalLightShadows', 0, 'shadowBias' ) ], - 0.001 ), 'shadow bias' );
				assert.ok( near( f[ at( 'directionalLightShadows', 0, 'shadowNormalBias' ) ], 0.02 ), 'shadow normal bias' );
				assert.deepEqual( Array.from( f.subarray( at( 'directionalLightShadows', 0, 'shadowMapSize' ), at( 'directionalLightShadows', 0, 'shadowMapSize' ) + 2 ) ), [ 1024, 512 ] );
				assert.deepEqual( Array.from( f.subarray( at( 'directionalShadowMatrix', 0, null ) + 12, at( 'directionalShadowMatrix', 0, null ) + 15 ) ), [ 7, 8, 9 ] );

				const p = lights.state.point[ 0 ];
				assert.ok( near( f[ at( 'pointLights', 0, 'position' ) + 2 ], p.position.z ), 'point position (view space)' );
				assert.ok( near( f[ at( 'pointLights', 0, 'distance' ) ], 12 ) && near( f[ at( 'pointLights', 0, 'decay' ) ], 2 ), 'point distance and decay' );

				assert.ok( near( f[ at( 'spotLights', 0, 'coneCos' ) ], Math.cos( 0.5 ) ), 'spot cone' );
				assert.ok( near( f[ at( 'spotLights', 0, 'color' ) + 2 ], 4 ), 'spot color' );

				assert.ok( near( f[ at( 'hemisphereLights', 0, 'skyColor' ) ], 0.5 ), 'hemisphere sky color' );

			} );

		} );

	} );

} );
