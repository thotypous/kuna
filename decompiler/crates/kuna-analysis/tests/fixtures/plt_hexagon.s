	.text
	.globl	caller
	.type	caller, @function
	.p2align 4
caller:
	{ allocframe(#0) }
	{ call first@PLT }
	{ call second@PLT }
	{ r0 = add(r0, #1) }
	{ dealloc_return }
	.size	caller, .-caller
