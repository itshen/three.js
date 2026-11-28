// YEOU: export a vendored snapshot of this fork into a consumer project.
//
// Consumer projects do not depend on this repository directly. Each one keeps a
// snapshot (for example `packages/three` in a pnpm workspace) and refreshes it
// with this script, so clones and deployments never need this repository.
//
// Usage:
//   node utils/exportVendor.mjs <target-dir> [--keep-dirty]
//
// What is copied: the npm "files" set that consumers import at build time:
//   build/three.module.js, build/three.cjs, examples/jsm/** (without the
//   runtime-loaded decoders listed in SKIP), examples/fonts/** (typeface JSON only),
//   LICENSE, README.md. The snapshot contains text files only.
// What is left out on purpose:
//   - src/ and the WebGPU / minified builds: not imported by consumers.
//   - Decoders that are fetched by URL at runtime (draco, basis, rhino3dm, ammo).
//     Consumers that need them host them themselves (setDecoderPath / setTranscoderPath).
//
// The target directory is replaced entirely. A FORK.json file records the branch
// and commit the snapshot came from. The script refuses to export from a dirty
// source tree or a stale build unless --keep-dirty is given, so a snapshot always
// matches a commit.

import { execFileSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync, readdirSync } from 'node:fs';
import { dirname, join, relative, resolve, sep } from 'node:path';

const ROOT = resolve( dirname( process.argv[ 1 ] ), '..' );

const COPY = [
	'build/three.module.js',
	'build/three.cjs',
	'examples/jsm',
	'examples/fonts',
	'LICENSE',
	'README.md'
];

const SKIP = [
	/\.wasm$/,
	/\.ttf$/,
	/^examples\/jsm\/libs\/draco\//,
	/^examples\/jsm\/libs\/basis\//,
	/^examples\/jsm\/libs\/rhino3dm\//,
	/^examples\/jsm\/libs\/ammo\.wasm\.js$/
];

function git( ...args ) {

	return execFileSync( 'git', args, { cwd: ROOT, encoding: 'utf8' } ).trim();

}

function newestMtime( dir ) {

	let t = 0;
	for ( const name of readdirSync( dir, { withFileTypes: true } ) ) {

		const p = join( dir, name.name );
		t = Math.max( t, name.isDirectory() ? newestMtime( p ) : statSync( p ).mtimeMs );

	}

	return t;

}

function main() {

	const args = process.argv.slice( 2 );
	const keepDirty = args.includes( '--keep-dirty' );
	const target = args.find( ( a ) => ! a.startsWith( '--' ) );
	if ( ! target ) {

		console.error( 'usage: node utils/exportVendor.mjs <target-dir> [--keep-dirty]' );
		process.exit( 2 );

	}

	const out = resolve( target );
	if ( out === ROOT || ROOT.startsWith( out + sep ) ) {

		console.error( `refusing to export into ${out}` );
		process.exit( 2 );

	}

	const dirty = git( 'status', '--porcelain', '--', 'src', 'build', 'examples/jsm', 'examples/fonts' );
	const stale = newestMtime( join( ROOT, 'src' ) ) > statSync( join( ROOT, 'build/three.module.js' ) ).mtimeMs;
	if ( ! keepDirty && ( dirty || stale ) ) {

		console.error( dirty ? `uncommitted changes:\n${dirty}` : 'build/ is older than src/: run `npm run build` and commit it first' );
		process.exit( 1 );

	}

	const pkg = JSON.parse( readFileSync( join( ROOT, 'package.json' ), 'utf8' ) );
	const exportsMap = { ...pkg.exports };
	delete exportsMap[ './src/*' ];
	delete exportsMap[ './webgpu' ];
	delete exportsMap[ './tsl' ];

	rmSync( out, { recursive: true, force: true } );
	mkdirSync( out, { recursive: true } );

	let files = 0;
	let bytes = 0;
	for ( const item of COPY ) {

		const from = join( ROOT, item );
		if ( ! existsSync( from ) ) throw new Error( `missing ${item}` );
		cpSync( from, join( out, item ), {
			recursive: true,
			filter: ( src ) => {

				const rel = relative( ROOT, src ).split( sep ).join( '/' );
				if ( SKIP.some( ( re ) => re.test( rel ) || re.test( rel + '/' ) ) ) return false;
				if ( statSync( src ).isFile() ) {

					files ++;
					bytes += statSync( src ).size;

				}

				return true;

			}
		} );

	}

	const vendored = {
		name: pkg.name,
		version: pkg.version,
		description: 'Vendored snapshot of a customized three.js. Do not edit here: change the fork and export again.',
		type: pkg.type,
		main: './build/three.cjs',
		module: './build/three.module.js',
		exports: exportsMap,
		sideEffects: false,
		license: pkg.license
	};
	writeFileSync( join( out, 'package.json' ), JSON.stringify( vendored, null, 2 ) + '\n' );

	const fork = {
		branch: git( 'rev-parse', '--abbrev-ref', 'HEAD' ),
		commit: git( 'rev-parse', '--short=10', 'HEAD' ),
		committedAt: git( 'log', '-1', '--format=%cI' ),
		base: pkg.version,
		dirty: Boolean( dirty || stale )
	};
	writeFileSync( join( out, 'FORK.json' ), JSON.stringify( fork, null, 2 ) + '\n' );

	console.log( `exported ${fork.branch}@${fork.commit} -> ${out} (${files} files, ${( bytes / 1048576 ).toFixed( 1 )} MB)` );

}

main();
