// YEOU: shared per-render uniform blocks (WebGLRenderer.yeou.sharedFrameUBO).
//
// Upstream sets the camera uniforms (projectionMatrix, viewMatrix, cameraPosition, isOrthographic, logDepthBufFC) and,
// for lit materials, every light and shadow uniform (light structs, shadow parameters, shadow matrices) program by
// program: each program switch walks and compares all of them again, and re-uploads whatever its own copy lacks. With
// hundreds of program switches per frame that is several milliseconds of CPU in a large scene.
//
// Here those values live in two std140 uniform blocks without instance names, so the shader code keeps using the
// same names:
//   yeouCamera  every non-raw program;
//   yeouLights  programs of materials that need lights (the lights block layout follows the light counts).
// The renderer writes one small buffer per camera and one per lights state, uploads it only when the values changed,
// and binds it to a fixed binding point; a program switch costs nothing for these values.
//
// Shader source compatibility: after #include resolution, every default-block declaration of a block member with the
// same type (and array size) is removed, together with the light struct definitions, so chunk copies and patched
// shaders that redeclare `projectionMatrix` or `directionalShadowMatrix` keep compiling. A declaration with another
// type, an unknown size, or any other leftover turns that block off for the program (old per-program uniforms).

const CAMERA_BLOCK = 'yeouCamera';
const LIGHTS_BLOCK = 'yeouLights';

// Names a ShaderMaterial may hold in its own `uniforms` to override the renderer's camera values (upstream uploads
// material uniforms after the camera ones). Such materials keep the per-program camera uniforms.
const CAMERA_NAMES = [ 'projectionMatrix', 'viewMatrix', 'cameraPosition', 'isOrthographic', 'logDepthBufFC' ];

// Light structs as declared by lights_pars_begin and shadowmap_pars_*; member order is kept so std140 offsets are known.
const STRUCTS = {
	DirectionalLight: [[ 'vec3', 'direction' ], [ 'vec3', 'color' ]],
	PointLight: [[ 'vec3', 'position' ], [ 'vec3', 'color' ], [ 'float', 'distance' ], [ 'float', 'decay' ]],
	SpotLight: [[ 'vec3', 'position' ], [ 'vec3', 'direction' ], [ 'vec3', 'color' ], [ 'float', 'distance' ], [ 'float', 'decay' ], [ 'float', 'coneCos' ], [ 'float', 'penumbraCos' ]],
	RectAreaLight: [[ 'vec3', 'color' ], [ 'vec3', 'position' ], [ 'vec3', 'halfWidth' ], [ 'vec3', 'halfHeight' ]],
	HemisphereLight: [[ 'vec3', 'direction' ], [ 'vec3', 'skyColor' ], [ 'vec3', 'groundColor' ]],
	DirectionalLightShadow: [[ 'float', 'shadowIntensity' ], [ 'float', 'shadowBias' ], [ 'float', 'shadowNormalBias' ], [ 'float', 'shadowRadius' ], [ 'vec2', 'shadowMapSize' ]],
	SpotLightShadow: [[ 'float', 'shadowIntensity' ], [ 'float', 'shadowBias' ], [ 'float', 'shadowNormalBias' ], [ 'float', 'shadowRadius' ], [ 'vec2', 'shadowMapSize' ]],
	PointLightShadow: [[ 'float', 'shadowIntensity' ], [ 'float', 'shadowBias' ], [ 'float', 'shadowNormalBias' ], [ 'float', 'shadowRadius' ], [ 'vec2', 'shadowMapSize' ], [ 'float', 'shadowCameraNear' ], [ 'float', 'shadowCameraFar' ]]
};

const STRUCT_NAMES = Object.keys( STRUCTS );

// std140 base alignment and size in bytes of the basic types used here.
const BASIC = {
	float: { align: 4, size: 4 },
	bool: { align: 4, size: 4 },
	vec2: { align: 8, size: 8 },
	vec3: { align: 16, size: 12 },
	vec4: { align: 16, size: 16 },
	mat4: { align: 16, size: 64 }
};

function roundUp( n, m ) {

	return Math.ceil( n / m ) * m;

}

const _structLayouts = {};

// std140 layout of one light struct: { align, size, offsets: { member: byte offset } }.
function structLayout( name ) {

	let s = _structLayouts[ name ];

	if ( s === undefined ) {

		let offset = 0, align = 0;
		const offsets = {};

		for ( const [ type, member ] of STRUCTS[ name ] ) {

			const t = BASIC[ type ];
			offset = roundUp( offset, t.align );
			offsets[ member ] = offset;
			offset += t.size;
			align = Math.max( align, t.align );

		}

		align = roundUp( align, 16 ); // std140 rule 9: struct alignment rounds up to vec4
		s = _structLayouts[ name ] = { align: align, size: roundUp( offset, align ), offsets: offsets };

	}

	return s;

}

// std140 layout of a block. members: [ type, name, count ] (count 0 = not an array).
// Returns { size, members: [ { type, name, count, offset, stride } ], byName }.
function layoutStd140( members ) {

	let offset = 0;
	const out = [];
	const byName = {};

	for ( const [ type, name, count ] of members ) {

		const struct = STRUCTS[ type ] !== undefined ? structLayout( type ) : null;
		const t = struct !== null ? struct : BASIC[ type ];

		let align = t.align, stride = 0;

		if ( count > 0 || struct !== null ) align = roundUp( align, 16 ); // arrays and structs align to vec4
		if ( count > 0 ) stride = roundUp( t.size, 16 );

		offset = roundUp( offset, align );

		const m = { type: type, name: name, count: count, offset: offset, stride: stride };
		out.push( m );
		byName[ name ] = m;

		offset += count > 0 ? stride * count : t.size;
		if ( struct !== null || count > 0 ) offset = roundUp( offset, 16 ); // std140 rule 9/4: the next member starts on a vec4

	}

	return { size: roundUp( Math.max( offset, 16 ), 16 ), members: out, byName: byName };

}

// Light counts of a program, in the order of lightsSignature().
function lightCounts( parameters ) {

	return [
		parameters.numDirLights,
		parameters.numDirLightShadows,
		parameters.numSpotLights,
		parameters.numSpotLightShadows,
		parameters.numSpotLightShadows + parameters.numSpotLightMaps - parameters.numSpotLightShadowsWithMaps, // NUM_SPOT_LIGHT_COORDS
		parameters.numPointLights,
		parameters.numPointLightShadows,
		parameters.numHemiLights,
		parameters.numRectAreaLights
	];

}

function cameraMembers( logDepth ) {

	const m = [
		[ 'mat4', 'projectionMatrix', 0 ],
		[ 'mat4', 'viewMatrix', 0 ],
		[ 'vec3', 'cameraPosition', 0 ],
		[ 'bool', 'isOrthographic', 0 ]
	];

	if ( logDepth ) m.push( [ 'float', 'logDepthBufFC', 0 ] );

	return m;

}

function lightsMembers( counts ) {

	const [ dir, dirShadow, spot, spotShadow, spotCoords, point, pointShadow, hemi, rect ] = counts;

	const m = [
		[ 'vec3', 'ambientLightColor', 0 ],
		[ 'vec3', 'lightProbe', 9 ]
	];

	if ( dir > 0 ) m.push( [ 'DirectionalLight', 'directionalLights', dir ] );
	if ( dirShadow > 0 ) m.push( [ 'DirectionalLightShadow', 'directionalLightShadows', dirShadow ], [ 'mat4', 'directionalShadowMatrix', dirShadow ] );
	if ( spot > 0 ) m.push( [ 'SpotLight', 'spotLights', spot ] );
	if ( spotShadow > 0 ) m.push( [ 'SpotLightShadow', 'spotLightShadows', spotShadow ] );
	if ( spotCoords > 0 ) m.push( [ 'mat4', 'spotLightMatrix', spotCoords ] );
	if ( point > 0 ) m.push( [ 'PointLight', 'pointLights', point ] );
	if ( pointShadow > 0 ) m.push( [ 'PointLightShadow', 'pointLightShadows', pointShadow ], [ 'mat4', 'pointShadowMatrix', pointShadow ] );
	if ( hemi > 0 ) m.push( [ 'HemisphereLight', 'hemisphereLights', hemi ] );
	if ( rect > 0 ) m.push( [ 'RectAreaLight', 'rectAreaLights', rect ] );

	return m;

}

const _cameraLayouts = [];
const _lightsLayouts = new Map();

function cameraLayout( logDepth ) {

	const i = logDepth ? 1 : 0;
	if ( _cameraLayouts[ i ] === undefined ) _cameraLayouts[ i ] = layoutStd140( cameraMembers( logDepth ) );
	return _cameraLayouts[ i ];

}

function lightsSignature( counts ) {

	return counts.join( ',' );

}

function lightsLayout( counts ) {

	const sig = lightsSignature( counts );
	let layout = _lightsLayouts.get( sig );

	if ( layout === undefined ) {

		layout = layoutStd140( lightsMembers( counts ) );
		layout.sig = sig;
		layout.counts = counts.slice();
		_lightsLayouts.set( sig, layout );

	}

	return layout;

}

// GLSL text of a block. Members are highp in both stages so the vertex and fragment declarations match exactly.
function memberGLSL( type, name, count ) {

	const p = ( type === 'bool' || STRUCTS[ type ] !== undefined ) ? '' : 'highp ';
	return '\t' + p + type + ' ' + name + ( count > 0 ? '[ ' + count + ' ]' : '' ) + ';';

}

function blockGLSL( blockName, members ) {

	const lines = [ 'layout(std140) uniform ' + blockName + ' {' ];
	for ( const [ type, name, count ] of members ) lines.push( memberGLSL( type, name, count ) );
	lines.push( '};' );
	return lines.join( '\n' );

}

function structsGLSL() {

	const lines = [];

	for ( const name of STRUCT_NAMES ) {

		lines.push( 'struct ' + name + ' {' );
		for ( const [ type, member ] of STRUCTS[ name ] ) lines.push( '\thighp ' + type + ' ' + member + ';' );
		lines.push( '};' );

	}

	return lines.join( '\n' );

}

const _declPattern = /\buniform\s+(?:(?:highp|mediump|lowp)\s+)?([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*(?:\[\s*([^\]]*?)\s*\])?\s*;/g;
const _structPattern = new RegExp( '\\bstruct\\s+(' + STRUCT_NAMES.join( '|' ) + ')\\s*\\{([^}]*)\\}\\s*;', 'g' );

function normalizeStructBody( body ) {

	return body.replace( /\/\/[^\n]*|\/\*[\s\S]*?\*\//g, '' ).replace( /\b(highp|mediump|lowp)\b/g, '' ).replace( /\s+/g, '' );

}

const _structBodies = {};

for ( const name of STRUCT_NAMES ) _structBodies[ name ] = STRUCTS[ name ].map( ( [ type, member ] ) => type + member + ';' ).join( '' );

// Removes default-block declarations of `members` (and, with structs = true, the light struct definitions) from one
// resolved shader source. Returns the new source, or null when a same-name declaration does not match the block
// (other type or array size) or a declaration remains that this cannot remove.
function stripShared( source, members, structs ) {

	const want = {};
	for ( const [ type, name, count ] of members ) want[ name ] = { type: type, count: count };

	let ok = true;

	let out = source.replace( _declPattern, ( match, type, name, size ) => {

		const w = want[ name ];
		if ( w === undefined ) return match;

		const count = size === undefined ? 0 : Number( size );

		if ( type !== w.type || count !== w.count || ( size !== undefined && ! /^\d+$/.test( size ) ) ) {

			ok = false;
			return match;

		}

		return '';

	} );

	if ( ok === false ) return null;

	if ( structs ) {

		out = out.replace( _structPattern, ( match, name, body ) => {

			if ( normalizeStructBody( body ) !== _structBodies[ name ] ) ok = false;
			return '';

		} );

		if ( ok === false ) return null;
		if ( new RegExp( '\\bstruct\\s+(' + STRUCT_NAMES.join( '|' ) + ')\\b' ).test( out ) ) return null;

	}

	const names = Object.keys( want );

	if ( names.length > 0 && new RegExp( '\\buniform\\b[^;]*\\b(' + names.join( '|' ) + ')\\b' ).test( out ) ) return null;

	return out;

}

function hasOwnCameraUniform( uniforms ) {

	if ( uniforms === undefined || uniforms === null ) return false;

	for ( let i = 0; i < CAMERA_NAMES.length; i ++ ) {

		if ( Object.prototype.hasOwnProperty.call( uniforms, CAMERA_NAMES[ i ] ) ) return true;

	}

	return false;

}

// Decides which blocks a program uses and rewrites its resolved sources. Called by WebGLProgram.
// Returns { camera, lights, counts, vertexShader, fragmentShader, prefix } (prefix: GLSL for both stages).
function frameBlocks( parameters, vertexShader, fragmentShader ) {

	const result = { camera: false, lights: false, counts: null, vertexShader: vertexShader, fragmentShader: fragmentShader, prefix: '' };

	if ( parameters.isRawShaderMaterial === true ) return result;

	let camera = parameters.yeouCameraUBO === true && hasOwnCameraUniform( parameters.uniforms ) === false;
	const lights = parameters.yeouLightsUBO === true;

	const camMembers = cameraMembers( parameters.logarithmicDepthBuffer === true );
	const counts = lightCounts( parameters );
	const lightMembers = lightsMembers( counts );

	let vs = vertexShader, fs = fragmentShader;

	if ( camera ) {

		const v = stripShared( vs, camMembers, false );
		const f = v !== null ? stripShared( fs, camMembers, false ) : null;

		if ( v !== null && f !== null ) {

			vs = v; fs = f;

		} else {

			camera = false;

		}

	}

	let useLights = false;

	if ( lights ) {

		const v = stripShared( vs, lightMembers, true );
		const f = v !== null ? stripShared( fs, lightMembers, true ) : null;

		if ( v !== null && f !== null ) {

			vs = v; fs = f;
			useLights = true;

		}

	}

	const prefix = [];
	if ( camera ) prefix.push( blockGLSL( CAMERA_BLOCK, camMembers ) );

	// Upstream only uploads isOrthographic for the materials listed in WebGLPrograms (yeouOrthoUniform); the others
	// keep the uniform's initial false under every camera (an orthographic shadow camera included, which tree impostor
	// depth materials rely on). The block holds the real value, so those programs read the constant instead.
	if ( camera && parameters.yeouOrthoUniform !== true ) prefix.push( '#define isOrthographic false' );

	if ( useLights ) prefix.push( structsGLSL(), blockGLSL( LIGHTS_BLOCK, lightMembers ) );

	result.camera = camera;
	result.lights = useLights;
	result.counts = useLights ? counts : null;
	result.vertexShader = vs;
	result.fragmentShader = fs;
	result.prefix = prefix.join( '\n' );

	return result;

}

// Binding points: the top two of the context, so WebGLUniformsGroups (allocating from 0) does not collide.
const _bindings = new WeakMap();

function frameBindings( gl ) {

	let b = _bindings.get( gl );

	if ( b === undefined ) {

		const max = gl.getParameter( gl.MAX_UNIFORM_BUFFER_BINDINGS );
		b = { camera: max - 1, lights: max - 2 };
		_bindings.set( gl, b );

	}

	return b;

}

// Fills the camera block. f / u: Float32Array / Uint32Array views of the same buffer.
function writeCamera( f, u, layout, projectionMatrix, viewMatrix, position, isOrthographic, logDepthBufFC ) {

	const by = layout.byName;
	const pe = projectionMatrix.elements, ve = viewMatrix.elements;
	const po = by.projectionMatrix.offset >> 2, vo = by.viewMatrix.offset >> 2, co = by.cameraPosition.offset >> 2;

	for ( let i = 0; i < 16; i ++ ) {

		f[ po + i ] = pe[ i ];
		f[ vo + i ] = ve[ i ];

	}

	f[ co ] = position.x; f[ co + 1 ] = position.y; f[ co + 2 ] = position.z;
	u[ by.isOrthographic.offset >> 2 ] = isOrthographic ? 1 : 0;

	if ( by.logDepthBufFC !== undefined ) f[ by.logDepthBufFC.offset >> 2 ] = logDepthBufFC;

}

function writeVec3( f, o, v ) {

	f[ o ] = v.x; f[ o + 1 ] = v.y; f[ o + 2 ] = v.z;

}

function writeColor( f, o, c ) {

	f[ o ] = c.r; f[ o + 1 ] = c.g; f[ o + 2 ] = c.b;

}

function writeMat4( f, o, m ) {

	const e = m.elements;
	for ( let i = 0; i < 16; i ++ ) f[ o + i ] = e[ i ];

}

function writeShadow( f, o, s, offsets, point ) {

	f[ o + ( offsets.shadowIntensity >> 2 ) ] = s.shadowIntensity;
	f[ o + ( offsets.shadowBias >> 2 ) ] = s.shadowBias;
	f[ o + ( offsets.shadowNormalBias >> 2 ) ] = s.shadowNormalBias;
	f[ o + ( offsets.shadowRadius >> 2 ) ] = s.shadowRadius;
	f[ o + ( offsets.shadowMapSize >> 2 ) ] = s.shadowMapSize.x;
	f[ o + ( offsets.shadowMapSize >> 2 ) + 1 ] = s.shadowMapSize.y;

	if ( point ) {

		f[ o + ( offsets.shadowCameraNear >> 2 ) ] = s.shadowCameraNear;
		f[ o + ( offsets.shadowCameraFar >> 2 ) ] = s.shadowCameraFar;

	}

}

// Fills the lights block from WebGLLights.state with the layout of the program's light counts. Entries the state does
// not have (never expected: programs follow lights.state.version) are left zero.
function writeLights( f, layout, state ) {

	f.fill( 0 );

	const by = layout.byName;

	const a = by.ambientLightColor.offset >> 2;
	f[ a ] = state.ambient[ 0 ]; f[ a + 1 ] = state.ambient[ 1 ]; f[ a + 2 ] = state.ambient[ 2 ];

	const p = by.lightProbe;
	for ( let i = 0; i < 9; i ++ ) writeVec3( f, ( p.offset + i * p.stride ) >> 2, state.probe[ i ] );

	let m = by.directionalLights;

	if ( m !== undefined ) {

		const o = structLayout( 'DirectionalLight' ).offsets;

		for ( let i = 0; i < m.count; i ++ ) {

			const l = state.directional[ i ];
			if ( l === undefined ) continue;
			const b = ( m.offset + i * m.stride ) >> 2;
			writeVec3( f, b + ( o.direction >> 2 ), l.direction );
			writeColor( f, b + ( o.color >> 2 ), l.color );

		}

	}

	m = by.directionalLightShadows;

	if ( m !== undefined ) {

		const o = structLayout( 'DirectionalLightShadow' ).offsets;
		const mm = by.directionalShadowMatrix;

		for ( let i = 0; i < m.count; i ++ ) {

			const s = state.directionalShadow[ i ];
			if ( s !== undefined ) writeShadow( f, ( m.offset + i * m.stride ) >> 2, s, o, false );
			const x = state.directionalShadowMatrix[ i ];
			if ( x !== undefined ) writeMat4( f, ( mm.offset + i * mm.stride ) >> 2, x );

		}

	}

	m = by.spotLights;

	if ( m !== undefined ) {

		const o = structLayout( 'SpotLight' ).offsets;

		for ( let i = 0; i < m.count; i ++ ) {

			const l = state.spot[ i ];
			if ( l === undefined ) continue;
			const b = ( m.offset + i * m.stride ) >> 2;
			writeVec3( f, b + ( o.position >> 2 ), l.position );
			writeVec3( f, b + ( o.direction >> 2 ), l.direction );
			writeColor( f, b + ( o.color >> 2 ), l.color );
			f[ b + ( o.distance >> 2 ) ] = l.distance;
			f[ b + ( o.decay >> 2 ) ] = l.decay;
			f[ b + ( o.coneCos >> 2 ) ] = l.coneCos;
			f[ b + ( o.penumbraCos >> 2 ) ] = l.penumbraCos;

		}

	}

	m = by.spotLightShadows;

	if ( m !== undefined ) {

		const o = structLayout( 'SpotLightShadow' ).offsets;

		for ( let i = 0; i < m.count; i ++ ) {

			const s = state.spotShadow[ i ];
			if ( s !== undefined ) writeShadow( f, ( m.offset + i * m.stride ) >> 2, s, o, false );

		}

	}

	m = by.spotLightMatrix;

	if ( m !== undefined ) {

		for ( let i = 0; i < m.count; i ++ ) {

			const x = state.spotLightMatrix[ i ];
			if ( x !== undefined ) writeMat4( f, ( m.offset + i * m.stride ) >> 2, x );

		}

	}

	m = by.pointLights;

	if ( m !== undefined ) {

		const o = structLayout( 'PointLight' ).offsets;

		for ( let i = 0; i < m.count; i ++ ) {

			const l = state.point[ i ];
			if ( l === undefined ) continue;
			const b = ( m.offset + i * m.stride ) >> 2;
			writeVec3( f, b + ( o.position >> 2 ), l.position );
			writeColor( f, b + ( o.color >> 2 ), l.color );
			f[ b + ( o.distance >> 2 ) ] = l.distance;
			f[ b + ( o.decay >> 2 ) ] = l.decay;

		}

	}

	m = by.pointLightShadows;

	if ( m !== undefined ) {

		const o = structLayout( 'PointLightShadow' ).offsets;
		const mm = by.pointShadowMatrix;

		for ( let i = 0; i < m.count; i ++ ) {

			const s = state.pointShadow[ i ];
			if ( s !== undefined ) writeShadow( f, ( m.offset + i * m.stride ) >> 2, s, o, true );
			const x = state.pointShadowMatrix[ i ];
			if ( x !== undefined ) writeMat4( f, ( mm.offset + i * mm.stride ) >> 2, x );

		}

	}

	m = by.hemisphereLights;

	if ( m !== undefined ) {

		const o = structLayout( 'HemisphereLight' ).offsets;

		for ( let i = 0; i < m.count; i ++ ) {

			const l = state.hemi[ i ];
			if ( l === undefined ) continue;
			const b = ( m.offset + i * m.stride ) >> 2;
			writeVec3( f, b + ( o.direction >> 2 ), l.direction );
			writeColor( f, b + ( o.skyColor >> 2 ), l.skyColor );
			writeColor( f, b + ( o.groundColor >> 2 ), l.groundColor );

		}

	}

	m = by.rectAreaLights;

	if ( m !== undefined ) {

		const o = structLayout( 'RectAreaLight' ).offsets;

		for ( let i = 0; i < m.count; i ++ ) {

			const l = state.rectArea[ i ];
			if ( l === undefined ) continue;
			const b = ( m.offset + i * m.stride ) >> 2;
			writeColor( f, b + ( o.color >> 2 ), l.color );
			writeVec3( f, b + ( o.position >> 2 ), l.position );
			writeVec3( f, b + ( o.halfWidth >> 2 ), l.halfWidth );
			writeVec3( f, b + ( o.halfHeight >> 2 ), l.halfHeight );

		}

	}

}

// Copies `src` into `dst` and returns true when any 32-bit word differs (bit comparison, so -0 / NaN changes count).
function copyChanged( dst, src ) {

	let changed = false;

	for ( let i = 0, n = src.length; i < n; i ++ ) {

		if ( dst[ i ] !== src[ i ] ) {

			dst[ i ] = src[ i ];
			changed = true;

		}

	}

	return changed;

}

const CAMERA_SLOTS = 16;
const LIGHTS_SLOTS = 8;

// Runtime part, one per WebGLRenderer context. The renderer calls
//   touch()                 whenever light values may have changed (render start and end, setupLights, setupLightsView,
//                           after the shadow pass) so the next lit draw refreshes the lights buffer;
//   useCamera( camera, … )  for a program with the camera block on the occasions upstream re-uploads camera uniforms
//                           (program switch, camera switch); the values are compared then;
//   useLights( lights, counts ) before every draw of a program with the lights block (cheap when nothing changed).
// Buffers are pooled per camera and per lights state (LRU), so a frame that alternates between the main camera,
// shadow cameras and reflection cameras rebinds instead of rewriting, and a buffer is only rewritten when its values
// really changed.
function WebGLFrameUniforms( gl, capabilities ) {

	const bindings = frameBindings( gl );
	const logDepth = capabilities.logarithmicDepthBuffer === true;
	const camLayout = cameraLayout( logDepth );

	const camScratch = new ArrayBuffer( camLayout.size );
	const camF = new Float32Array( camScratch );
	const camU = new Uint32Array( camScratch );

	const cameraSlots = [];
	const lightsSlots = [];

	let serial = 0;
	let clock = 0;
	let boundCamera = null;
	let boundLights = null;

	const stats = { cameraUploads: 0, lightsUploads: 0, binds: 0 };

	function touch() {

		serial ++;

	}

	function reset() {

		boundCamera = null;
		boundLights = null;
		serial ++;

	}

	function slotFor( slots, key, max, size ) {

		let lru = null;

		for ( let i = 0, n = slots.length; i < n; i ++ ) {

			const s = slots[ i ];

			if ( s.key === key ) {

				s.used = ++ clock;
				return s;

			}

			if ( lru === null || s.used < lru.used ) lru = s;

		}

		let slot;

		if ( slots.length < max ) {

			slot = { key: null, used: 0, buffer: gl.createBuffer(), size: 0, data: null, words: null, serial: - 1, sig: null };
			slots.push( slot );

		} else {

			slot = lru; // evicted: its contents are rewritten below

		}

		slot.key = key;
		slot.used = ++ clock;
		slot.serial = - 1;
		slot.sig = null;

		if ( slot.size !== size ) allocate( slot, size );
		else slot.words.fill( 0xffffffff ); // forces the next comparison to upload

		return slot;

	}

	function allocate( slot, size ) {

		slot.size = size;
		slot.data = new ArrayBuffer( size );
		slot.words = new Uint32Array( slot.data ).fill( 0xffffffff );

		gl.bindBuffer( gl.UNIFORM_BUFFER, slot.buffer );
		gl.bufferData( gl.UNIFORM_BUFFER, size, gl.DYNAMIC_DRAW );
		gl.bindBuffer( gl.UNIFORM_BUFFER, null );

	}

	function upload( slot, binding ) {

		gl.bindBufferBase( gl.UNIFORM_BUFFER, binding, slot.buffer );
		gl.bufferSubData( gl.UNIFORM_BUFFER, 0, slot.words );
		stats.binds ++;

	}

	function cameraBound( camera ) {

		return boundCamera !== null && boundCamera.key === camera;

	}

	function useCamera( camera, projectionMatrix, position, logDepthBufFC ) {

		const slot = slotFor( cameraSlots, camera, CAMERA_SLOTS, camLayout.size );

		writeCamera( camF, camU, camLayout, projectionMatrix, camera.matrixWorldInverse, position, camera.isOrthographicCamera === true, logDepthBufFC );

		if ( copyChanged( slot.words, camU ) ) {

			upload( slot, bindings.camera );
			stats.cameraUploads ++;
			boundCamera = slot;

		} else if ( boundCamera !== slot ) {

			gl.bindBufferBase( gl.UNIFORM_BUFFER, bindings.camera, slot.buffer );
			stats.binds ++;
			boundCamera = slot;

		}

	}

	let lightsF = null, lightsU = null;

	function useLights( lights, counts ) {

		const layout = lightsLayout( counts );

		if ( boundLights !== null && boundLights.key === lights && boundLights.serial === serial && boundLights.sig === layout.sig ) return;

		const slot = slotFor( lightsSlots, lights, LIGHTS_SLOTS, layout.size );

		if ( slot.serial !== serial || slot.sig !== layout.sig ) {

			if ( slot.size !== layout.size ) allocate( slot, layout.size );

			if ( lightsF === null || lightsF.byteLength !== layout.size ) {

				const buffer = new ArrayBuffer( layout.size );
				lightsF = new Float32Array( buffer );
				lightsU = new Uint32Array( buffer );

			}

			writeLights( lightsF, layout, lights.state );

			slot.serial = serial;
			slot.sig = layout.sig;

			if ( copyChanged( slot.words, lightsU ) ) {

				upload( slot, bindings.lights );
				stats.lightsUploads ++;
				boundLights = slot;
				return;

			}

		}

		if ( boundLights !== slot ) {

			gl.bindBufferBase( gl.UNIFORM_BUFFER, bindings.lights, slot.buffer );
			stats.binds ++;
			boundLights = slot;

		}

	}

	function dispose() {

		for ( const s of cameraSlots ) gl.deleteBuffer( s.buffer );
		for ( const s of lightsSlots ) gl.deleteBuffer( s.buffer );

		cameraSlots.length = 0;
		lightsSlots.length = 0;
		boundCamera = null;
		boundLights = null;

	}

	return {
		bindings: bindings,
		stats: stats,
		touch: touch,
		reset: reset,
		cameraBound: cameraBound,
		useCamera: useCamera,
		useLights: useLights,
		dispose: dispose
	};

}

export {
	WebGLFrameUniforms,
	STRUCTS,
	CAMERA_BLOCK,
	LIGHTS_BLOCK,
	CAMERA_NAMES,
	frameBlocks,
	frameBindings,
	hasOwnCameraUniform,
	stripShared,
	layoutStd140,
	cameraLayout,
	lightsLayout,
	cameraMembers,
	lightsMembers,
	lightCounts,
	structLayout,
	writeCamera,
	writeLights
};
