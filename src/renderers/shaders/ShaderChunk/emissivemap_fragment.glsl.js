export default /* glsl */`
#ifdef USE_EMISSIVEMAP

	#ifdef YEOU_LOD_BIAS

		vec4 emissiveColor = texture2D( emissiveMap, vEmissiveMapUv, yeouLodBias );

	#else

		vec4 emissiveColor = texture2D( emissiveMap, vEmissiveMapUv );

	#endif

	totalEmissiveRadiance *= emissiveColor.rgb;

#endif
`;
