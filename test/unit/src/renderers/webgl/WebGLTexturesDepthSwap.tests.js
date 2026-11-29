/* global QUnit */

// YEOU: depth attachment swap (WebGLRenderer.yeou.depthAttachmentSwap). A mock context keeps the attachment table of
// each framebuffer and applies the WebGL2 completeness rule "depth and stencil attachments, when both present, must
// be the same image", which is what the browser reports as "Depth and stencil attachments are not the same".

import { WebGLTextures } from '../../../../../src/renderers/webgl/WebGLTextures.js';
import { WebGLProperties } from '../../../../../src/renderers/webgl/WebGLProperties.js';
import { WebGLRenderTarget } from '../../../../../src/renderers/WebGLRenderTarget.js';
import { DepthTexture } from '../../../../../src/textures/DepthTexture.js';
import { DepthFormat, DepthStencilFormat, FloatType, UnsignedInt248Type, UnsignedIntType } from '../../../../../src/constants.js';

const GL = {
	FRAMEBUFFER: 0x8D40,
	RENDERBUFFER: 0x8D41,
	TEXTURE_2D: 0x0DE1,
	TEXTURE0: 0x84C0,
	DEPTH_ATTACHMENT: 0x8D00,
	STENCIL_ATTACHMENT: 0x8D20,
	DEPTH_STENCIL_ATTACHMENT: 0x821A,
	DEPTH_COMPONENT24: 0x81A6,
	DEPTH24_STENCIL8: 0x88F0
};

function mockContext() {

	const att = new Map(); // framebuffer -> { depth, stencil }
	let bound = null;

	const table = () => {

		if ( ! att.has( bound ) ) att.set( bound, { depth: null, stencil: null } );
		return att.get( bound );

	};

	const attach = ( point, object ) => {

		const t = table();
		if ( point === GL.DEPTH_STENCIL_ATTACHMENT ) {

			t.depth = object;
			t.stencil = object;

		} else if ( point === GL.DEPTH_ATTACHMENT ) {

			t.depth = object;

		} else if ( point === GL.STENCIL_ATTACHMENT ) {

			t.stencil = object;

		}

	};

	const gl = Object.assign( {}, GL, {
		framebufferTexture2D: ( target, point, textarget, texture ) => attach( point, texture ),
		framebufferRenderbuffer: ( target, point, rbtarget, renderbuffer ) => attach( point, renderbuffer ),
		bindRenderbuffer: () => {},
		renderbufferStorage: () => {},
		createRenderbuffer: () => ( { renderbuffer: true } )
	} );

	const state = {
		bindFramebuffer: ( target, fb ) => {

			bound = fb;

		},
		bindTexture: () => {}
	};

	const complete = ( fb ) => {

		const t = att.get( fb ) || { depth: null, stencil: null };
		return ! ( t.depth && t.stencil && t.depth !== t.stencil );

	};

	return { gl, state, att, complete };

}

function setup( swap ) {

	const m = mockContext();
	const properties = new WebGLProperties();
	const extensions = { has: () => false, get: () => null };
	const capabilities = { maxSamples: 4 };
	const textures = new WebGLTextures( m.gl, extensions, m.state, properties, capabilities, {}, { memory: { textures: 0 } } );
	textures.yeouDepthSwap( swap );

	// a depth texture that is already on the GPU at the right size, so setTexture2D only binds it
	const gpuDepth = ( format, type ) => {

		const t = new DepthTexture( 4, 4, type, undefined, undefined, undefined, undefined, undefined, undefined, format );
		properties.get( t ).__webglTexture = { name: format === DepthStencilFormat ? 'depthStencilTexture' : 'depthTexture' };
		return t;

	};

	const target = ( options ) => {

		const rt = new WebGLRenderTarget( 4, 4, options );
		properties.get( rt ).__webglFramebuffer = { framebuffer: true };
		return rt;

	};

	return { m, properties, textures, gpuDepth, target };

}

export default QUnit.module( 'Renderers', () => {

	QUnit.module( 'WebGL', () => {

		QUnit.module( 'WebGLTextures depth attachment swap (YEOU)', () => {

			QUnit.test( 'DepthStencilFormat then DepthFormat leaves a complete framebuffer', ( assert ) => {

				const { m, properties, textures, gpuDepth, target } = setup( true );
				const ds = gpuDepth( DepthStencilFormat, FloatType );
				const d = gpuDepth( DepthFormat, FloatType );
				const rt = target( { depthTexture: ds } );
				const fb = properties.get( rt ).__webglFramebuffer;

				textures.setupDepthRenderbuffer( rt );
				assert.ok( m.complete( fb ), 'depth-stencil texture attached' );

				rt.depthTexture = d;
				textures.setupDepthRenderbuffer( rt );
				assert.strictEqual( m.att.get( fb ).depth, properties.get( d ).__webglTexture, 'depth point holds the new texture' );
				assert.strictEqual( m.att.get( fb ).stencil, null, 'stencil point detached' );
				assert.ok( m.complete( fb ), 'complete after the swap' );

			} );

			QUnit.test( 'DepthFormat then DepthStencilFormat and back stays complete', ( assert ) => {

				const { m, properties, textures, gpuDepth, target } = setup( true );
				const d = gpuDepth( DepthFormat, UnsignedIntType );
				const ds = gpuDepth( DepthStencilFormat, UnsignedInt248Type );
				const rt = target( { depthTexture: d } );
				const fb = properties.get( rt ).__webglFramebuffer;

				for ( const t of [ d, ds, d, ds ] ) {

					rt.depthTexture = t;
					textures.setupDepthRenderbuffer( rt );
					assert.ok( m.complete( fb ), `complete with ${t.format === DepthStencilFormat ? 'depth-stencil' : 'depth'} texture` );

				}

			} );

			QUnit.test( 'DepthStencilFormat texture then a depth-only renderbuffer stays complete', ( assert ) => {

				const { m, properties, textures, gpuDepth, target } = setup( true );
				const ds = gpuDepth( DepthStencilFormat, UnsignedInt248Type );
				const rt = target( { depthTexture: ds, stencilBuffer: false } );
				const fb = properties.get( rt ).__webglFramebuffer;

				textures.setupDepthRenderbuffer( rt );
				rt.depthTexture = null;
				textures.setupDepthRenderbuffer( rt );
				assert.strictEqual( m.att.get( fb ).stencil, null, 'stencil point detached' );
				assert.ok( m.complete( fb ), 'complete with the depth renderbuffer' );

			} );

			QUnit.test( 'switch off keeps the upstream behaviour (the reported bug)', ( assert ) => {

				const { m, properties, textures, gpuDepth, target } = setup( false );
				const ds = gpuDepth( DepthStencilFormat, FloatType );
				const d = gpuDepth( DepthFormat, FloatType );
				const rt = target( { depthTexture: ds } );
				const fb = properties.get( rt ).__webglFramebuffer;

				textures.setupDepthRenderbuffer( rt );
				rt.depthTexture = d;
				textures.setupDepthRenderbuffer( rt );
				assert.strictEqual( m.att.get( fb ).stencil, properties.get( ds ).__webglTexture, 'old depth-stencil texture left on the stencil point' );
				assert.notOk( m.complete( fb ), 'incomplete, as upstream r169' );

			} );

		} );

	} );

} );
